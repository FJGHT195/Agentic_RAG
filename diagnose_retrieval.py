"""
diagnose_retrieval.py —— 检索链路诊断脚本（独立于 1.py，不修改原文件）

作用：把 1.py 里 retrieve_docs 的每一步
      （向量 / BM25 / RRF 融合 / 整段 CrossEncoder 重排 / 句子级 CrossEncoder 重排）
      单独打出来，定位「相关 chunk 到底在哪一步丢的」，并对比整段重排 vs 句子级重排。

运行方式（务必用你跑 1.py 同一个 Python 解释器）：
    cd D:/pycharm/Code/Agentic_RAG
    python diagnose_retrieval.py

说明：本脚本复刻了 1.py 的切分方式（按 \n\n 一人一段）和重排逻辑（含 >0 阈值），
      因此诊断结果 = 生产环境真实行为。它不调用 Agent、不调用 Ragas，
      只需要 DASHSCOPE_API_KEY（首次会下载 Qwen3-Reranker-0.6B 权重）。
"""

import os
import re
import torch
import bm25s
import pkuseg
from dotenv import load_dotenv
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

load_dotenv()

# ============ 1. 复刻 1.py 的切分 ============
BOOK_PATH = r"D:\pycharm\Code\Agentic_RAG\Test\resources\BOOK.md"
with open(BOOK_PATH, "r", encoding="utf-8") as f:
    text = f.read()

raw_chunks = [c.strip() for c in text.split("\n\n") if c.strip()]
ds = []
for idx, content in enumerate(raw_chunks, 1):
    doc = Document(page_content=content, metadata={"source": f"person_{idx}"})
    doc.id = f"doc_{idx}"
    ds.append(doc)
print(f"知识库切分: {len(ds)} 个 chunk（每人一段，与 1.py 一致）")

# ============ 2. 复刻 1.py 的向量 / BM25 / RRF / 重排 ============
embeddings = DashScopeEmbeddings(
    model="text-embedding-v3",
    dashscope_api_key=os.getenv("DASHSCOPE_API_KEY"),
)
vectorstore = InMemoryVectorStore(embeddings)
vectorstore.add_documents(ds)

seg = pkuseg.pkuseg()


def create_bm25_index(metadata_corpus, index_path="./db/my_index2.bm25", k1=1.5, b=0.75):
    if os.path.exists(index_path):
        print(f"BM25 索引已存在，加载: {index_path}")
        return bm25s.BM25.load(index_path, load_corpus=True)
    print("未找到 BM25 索引，新建中...")
    corpus_tokens = [seg.cut(d["content"]) for d in metadata_corpus]
    ret = bm25s.BM25(k1=k1, b=b, corpus=metadata_corpus)
    ret.index(corpus_tokens)
    ret.save(index_path)
    return ret


metadata_corpus = [{"id": d.id, "content": d.page_content} for d in ds]
bm25_retriever = create_bm25_index(metadata_corpus)


def bm25_search(query, k=5):
    toks = [seg.cut(query)]
    results, scores = bm25_retriever.retrieve(toks, k=k)
    return [(results[0, i], scores[0, i]) for i in range(results.shape[1])]


def reciprocal_rank_fusion(ranked_lists, k=60):
    rrf, results = {}, {}
    for rl in ranked_lists:
        for rank, doc in enumerate(rl, 1):
            rrf[doc["id"]] = rrf.get(doc["id"], 0) + 1.0 / (k + rank)
            results[doc["id"]] = doc
    return [results[i] for i, _ in sorted(rrf.items(), key=lambda x: x[1], reverse=True)]


cross_model = CrossEncoder(
    "BAAI/bge-reranker-v2-m3",
    device="cuda" if torch.cuda.is_available() else "cpu",
)
if cross_model.tokenizer.pad_token is None:
    cross_model.tokenizer.pad_token = cross_model.tokenizer.eos_token
    cross_model.tokenizer.pad_token_id = cross_model.tokenizer.eos_token_id


def cross_encoder_rerank(query, docs, top_k=5):
    if not docs:
        return []
    scores = cross_model.predict([(query, d["content"]) for d in docs], batch_size=1)
    for i, s in enumerate(scores):
        docs[i]["score"] = float(s)
    sorted_docs = sorted(docs, key=lambda x: x["score"], reverse=True)
    positive_docs = [d for d in sorted_docs if d["score"] > 0]  # ← 1.py 原逻辑
    return positive_docs[:min(top_k, len(positive_docs))]


# ============ 3b. 句子级重排（Step 1 修复方案，独立于 1.py） ============
def split_sentences(text):
    """按中英文句号/问号/感叹号/分号/换行切句，避免整段 profile 稀释匹配信号。"""
    sents = re.split(r"(?<=[。！？!?；;\n])", text)
    return [s.strip() for s in sents if s.strip()]


def cross_encoder_rerank_sentlevel(query, docs, top_k=5):
    """句子级重排：query 比对每个 profile 拆出的句子，取每篇最佳句分回填。

    解决「RRF 捞对了、整段重排却把正确 chunk 打下去」的问题——
    正确答案往往只是长 profile 中的一两句，整段比对时信号被稀释。
    返回的仍是整段 profile（带 best-sentence 分数），与上游 evaluate 接口一致。
    """
    flat = []  # (doc_id, content, sentence)
    for d in docs:
        for s in split_sentences(d["content"]):
            flat.append((d["id"], d["content"], s))
    if not flat:
        return []
    pairs = [(query, s) for _, _, s in flat]
    scores = cross_model.predict(pairs, batch_size=1)
    doc_best = {}
    for (doc_id, content, _), sc in zip(flat, scores):
        sc = float(sc)
        if doc_id not in doc_best or sc > doc_best[doc_id]["score"]:
            doc_best[doc_id] = {"score": sc, "content": content}
    ranked = sorted(doc_best.values(), key=lambda x: x["score"], reverse=True)
    return ranked[:top_k]


def retrieve_docs(query, top_k=5):
    """与 1.py 完全一致，仅保留便于对照。"""
    v = vectorstore.similarity_search(query, k=5)
    b = bm25_search(query, k=5)
    if not v or not b:
        return []
    vr = [{"id": d.id, "content": d.page_content} for d in v]
    br = [d for d, _ in b]
    fused = reciprocal_rank_fusion([vr, br])
    return cross_encoder_rerank(query, fused, top_k)


# ============ 3. 诊断逻辑 ============
def find_rank(docs, gold):
    """返回 gold 关键词在 docs(top5) 中第一次出现的排名，找不到返回 None。"""
    for i, d in enumerate(docs, 1):
        if gold in d["content"]:
            return i
    return None


# (query, gold_hint) —— gold_hint 是该问题对应章节里「唯一出现」的词，用来判定相关 chunk
QUERIES = [
    ("鲁迅批判国民性的代表作是什么？", "呐喊"),
    ("梁启超如何定义新民？", "新民说"),
    ("罗尔斯正义论的核心原则？", "正义论"),
    ("桑德尔如何讨论公正问题？", "公正"),
    ("费孝通的差序格局出自哪本书？", "差序格局"),
    ("汪民安如何讨论身体与空间？", "身体、空间与后现代性"),
]


def diagnose():
    for q, gold in QUERIES:
        print("\n" + "=" * 72)
        print(f"Q: {q}")
        print(f"黄金 chunk 应含关键词: 「{gold}」")

        v = [{"id": d.id, "content": d.page_content} for d in vectorstore.similarity_search(q, k=5)]
        b_raw = bm25_search(q, k=5)
        b = [d for d, _ in b_raw]
        rrf = reciprocal_rank_fusion([v, b])
        reranked = cross_encoder_rerank(q, rrf, 5)
        sent_ranked = cross_encoder_rerank_sentlevel(q, rrf, 5)  # ← Step 1 句子级重排

        # 逐阶段看：相关 chunk 在哪一环掉出 top5
        for label, docs in [("向量", v), ("BM25", b), ("RRF", rrf),
                            ("整段重排", reranked), ("句子级重排", sent_ranked)]:
            r = find_rank(docs, gold)
            mark = f"✅ @#{r}" if r else "❌ 未进 top5"
            print(f"  [{label:8s}] 相关chunk: {mark}")

        if not reranked:
            print("  ⚠️ 整段重排结果为空！>0 阈值把所有 chunk 过滤掉了 → 这直接导致 ContextRecall=0")

        print("  整段重排 top5 明细:")
        for i, d in enumerate(reranked, 1):
            hit = gold in d["content"]
            tag = "✅" if hit else "  "
            print(f"    #{i} {tag} score={d.get('score'):.3f} | {d['content'][:32]}")

        print("  句子级重排 top5 明细:")
        for i, d in enumerate(sent_ranked, 1):
            hit = gold in d["content"]
            tag = "✅" if hit else "  "
            print(f"    #{i} {tag} score={d.get('score'):.3f} | {d['content'][:32]}")


if __name__ == "__main__":
    diagnose()
