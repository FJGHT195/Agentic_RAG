from typing import List, Dict, Tuple
import time
import os
import torch
import bm25s
import pkuseg
from collections import defaultdict

from langchain.tools import tool
from langchain.agents import create_agent
from langchain.messages import AIMessage
from langchain.chat_models import init_chat_model
from sentence_transformers import CrossEncoder
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_core.documents import Document
from langchain_community.embeddings import DashScopeEmbeddings
from dotenv import load_dotenv


load_dotenv()
os.environ["HF_ENDPOINT"] = "https://www.modelscope.cn"

# ==================== 1. 文档加载与切分 ====================
docs = ""
with open(r"D:\pycharm\Code\Agentic_RAG\Test\resources\中二知识笔记.md", "r", encoding="utf-8") as f:
    lines = f.readlines()
    docs = "".join(line for line in lines)

headers_to_split_on = [
    ("#", "Header 1"),
    ("##", "Header 2"),
    ("###", "Header 3"),
]
markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on)
chunks = markdown_splitter.split_text(docs)

idx = 1

def handle_doc_header(doc: Document):
    global idx
    m = doc.metadata
    doc.page_content = f"### {m['Header 3']}\n{doc.page_content}"
    doc.id = f"doc_{idx}"
    idx = idx + 1
    return doc

ds = [handle_doc_header(doc) for doc in chunks]

# ==================== 2. 向量库初始化 ====================
embeddings = DashScopeEmbeddings(
    model="text-embedding-v3", dashscope_api_key=os.getenv("DASHSCOPE_API_KEY")
)
vectorstore = InMemoryVectorStore(embeddings)
vectorstore.add_documents(ds)

# ==================== 3. BM25 索引初始化 ====================
seg = pkuseg.pkuseg()

def create_bm25_index(metadata_corpus, index_path="./db/my_index.bm25", k1=1.5, b=0.75):
    if os.path.exists(index_path):
        print(f"索引文件已存在，正在加载: {index_path}")
        retriever = bm25s.BM25.load(index_path, load_corpus=True)
    else:
        print(f"未找到索引文件，正在创建新索引...")
        corpus_tokens = [seg.cut(doc["content"]) for doc in metadata_corpus]
        retriever = bm25s.BM25(k1=k1, b=b, corpus=metadata_corpus)
        retriever.index(corpus_tokens)
        retriever.save(index_path)
        print(f"索引已保存至: {index_path}")
    return retriever

# 构建语料（id + content），与 doc_id 一一映射
metadata_corpus = [
    {"id": doc.id, "content": doc.page_content} for doc in ds
]

# 创建/加载 BM25 索引
bm25_retriever = create_bm25_index(metadata_corpus)

# ==================== 4. BM25 查询函数 ====================
def bm25_search(query: str, k: int = 3) -> List[Tuple[Dict, float]]:
    query_tokens = [seg.cut(query)]
    results, scores = bm25_retriever.retrieve(query_tokens, k=k)
    return [(results[0, i], scores[0, i]) for i in range(results.shape[1])]

# ==================== 5. 前置依赖：LLM + CrossEncoder ====================
rewrite_model = init_chat_model("deepseek-chat")

model = CrossEncoder(
    "BAAI/bge-reranker-v2-m3",
    device="cuda" if torch.cuda.is_available() else "cpu"
)

# ==================== 6. 查询改写 ====================
def rewrite_query(query: str, llm_model) -> str:
    rewrite_prompt = f"""将以下问题改写为适合检索的关键词形式。提取出核心概念，用空格分隔。只输出关键词不要解释。

问题：{query}
关键词："""
    response = llm_model.invoke(rewrite_prompt)
    rewritten = response.content.strip()
    print(f"[查询改写] '{query}' -> '{rewritten}'")
    return rewritten

# ==================== 7. RRF 融合 ====================
def reciprocal_rank_fusion(
        results_lists: List[List[Dict]],
        k: int = 60
) -> List[Dict]:
    fused_scores = defaultdict(float)
    doc_contents = {}

    for results in results_lists:
        for rank, doc in enumerate(results):
            doc_id = doc["id"]
            fused_scores[doc_id] += 1.0 / (k + rank + 1)
            if doc_id not in doc_contents:
                doc_contents[doc_id] = doc["content"]

    sorted_results = sorted(
        fused_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )
    return [
        {"id": doc_id, "content": doc_contents[doc_id]}
        for doc_id, _ in sorted_results
    ]

# ==================== 8. Cross-Encoder 精排 ====================
def cross_encoder_rerank(query: str, docs: List[Dict], top_k: int = 3) -> List[Dict]:
    if not docs:
        return []

    scores = model.predict([(query, doc["content"]) for doc in docs])

    for i, score in enumerate(scores):
        docs[i]["score"] = float(score)

    sorted_docs = sorted(docs, key=lambda x: x["score"], reverse=True)
    positive_docs = [doc for doc in sorted_docs if doc["score"] > 0]
    return positive_docs[:min(top_k, len(positive_docs))]

#抽离数据
def retrieve_documents(query: str, top_k: int = 3) -> List[Dict]:
    """
    执行完整的检索流程（查询改写 → 稠密检索 → BM25 → RRF → Cross-Encoder精排）
    返回排序后的文档列表，每个文档包含 id, content, score
    """
    # 1. 查询改写
    rewritten_query = rewrite_query(query, rewrite_model)

    # 2. 稠密检索
    vector_results = vectorstore.similarity_search(rewritten_query, k=top_k * 2)
    vector_rs = [
        {"id": doc.id, "content": doc.page_content}
        for doc in vector_results
    ]

    # 3. 稀疏检索（BM25）
    bm25_results = bm25_search(rewritten_query, k=top_k * 2)

    # 4. RRF 融合
    if not bm25_results:
        candidates = vector_rs
    else:
        bm25_rs = [doc for doc, _ in bm25_results]
        candidates = reciprocal_rank_fusion([vector_rs, bm25_rs])

    # 5. Cross-Encoder 精排
    final_docs = cross_encoder_rerank(query, candidates, top_k)
    return final_docs

#添加生成函数
def generate_answer(question: str, contexts: List[str]) -> str:
    """
    基于检索到的上下文生成答案。
    这里直接调用 LLM，不经过 Agent，确保答案完全基于提供的上下文。
    """
    context_text = "\n\n".join([f"[文档 {i + 1}]\n{c}" for i, c in enumerate(contexts)])

    prompt = f"""你是一个严谨的文档问答助手。请严格基于以下提供的文档内容回答问题。
如果文档中没有相关信息，请明确回答"根据提供的文档，无法找到相关信息"。
不要补充文档以外的知识。

{context_text}

问题：{question}
答案："""

    response = rewrite_model.invoke(prompt)
    return response.content.strip()
# ==================== 9. 检索工具（完整 RAG Pipeline）====================
@tool
def search_knowledge_base(query: str) -> str:
    """你是一位专业的文档问答系统，会根据指定的文档内容详细回答出用户的问题，并且严格遵循以下规则进行回答：
    1、当用户问题的答案可以根据提供的文档进行回答，请按照文档内容进行回答，并且清楚总结出引用文档的上下文。
    2、如果用户的问题无法通过文档内容进行回答，请诚实告诉用户你无法找到对应答案，并且以你最好的专家理解对该问题进行回答。
    3、如果获取文档失败，必须告诉用户，并以你最好的专家理解继续进行。
    4、在回答用户的问题之前，您必须查阅工具以获取最新信息。你的回答应该清晰、简洁、准确。不要有过多解释除非用户询问。
    搜索知识库，获取技术概念、框架说明等知识。需要查找资料时调用。
    """
    top_k = 3
    start_total = time.perf_counter()

    # 1. 查询改写
    rewritten_query = rewrite_query(query, rewrite_model)
    t1 = time.perf_counter()
    print(f"[1/5] 查询改写完成，耗时: {(t1 - start_total) * 1000:.2f} ms")

    # 2. 稠密检索
    vector_results = vectorstore.similarity_search(rewritten_query, k=top_k * 2)
    t2 = time.perf_counter()
    print(f"[2/5] 稠密检索完成，耗时: {(t2 - t1) * 1000:.2f} ms")

    # 3. 稀疏检索（BM25）
    bm25_results = bm25_search(rewritten_query, k=top_k * 2)
    t3 = time.perf_counter()
    print(f"[3/5] 稀疏检索完成，耗时: {(t3 - t2) * 1000:.2f} ms")

    # 统一格式
    vector_rs = [
        {"id": doc.id, "content": doc.page_content}
        for doc in vector_results
    ]

    # RRF 融合（如果 BM25 有结果）
    if not bm25_results:
        candidates = vector_rs
        print("[RRF] BM25 无结果，直接使用稠密检索结果")
    else:
        bm25_rs = [doc for doc, _ in bm25_results]
        candidates = reciprocal_rank_fusion([vector_rs, bm25_rs])
        print("[RRF] 融合完成")

    t4 = time.perf_counter()

    # 4. Cross-Encoder 精排
    final_docs = cross_encoder_rerank(query, candidates, top_k)
    t5 = time.perf_counter()
    print(f"[4/5] Cross-Encoder 精排完成，耗时: {(t5 - t4) * 1000:.2f} ms")

    if not final_docs:
        return "未找到高度相关的文档"

    docs_content = "\n\n".join(doc["content"] for doc in final_docs)

    print(f"\n{'=' * 30} Tool Message {'=' * 30}")
    for i, doc in enumerate(final_docs, 1):
        print(f"文档 {i} | Score: {doc['score']:.4f}\n{doc['content'][:300]}...")
    print(f"{'=' * 30}")

    return docs_content

# ==================== 10. Agent 定义 ====================
rag_agent = create_agent(
    model="deepseek-chat",
    tools=[search_knowledge_base],
    system_prompt="""
产品说明:
你是一位专业的文档问答系统，会根据指定的文档内容详细回答出用户的问题，并且严格遵循以下规则进行回答：
    1、当用户问题的答案可以根据提供的文档进行回答，请按照文档内容进行回答，并且清楚总结出引用文档的上下文。
    2、如果用户的问题无法通过文档内容进行回答，请诚实告诉用户你无法找到对应答案，并且以你最好的专家理解对该问题进行回答。
    3、如果获取文档失败，请告诉用户，并以你最好的专家理解继续进行。
    4、如果用户问了一个你不确定的问题，你必须使用 `search_knowledge_base` 工具来查阅相关文档。
    5、在回答用户的问题之前，您必须查阅工具以获取最新信息。你的回答应该清晰、简洁、准确。不要有过多解释除非用户询问。
    6、严格基于检索到的文档内容回答。如果文档只提到一句话，你就只总结那一句话，不要补充文档外的知识，不要过度扩展。
    7、如果文档信息不足，明确告知用户"知识库中关于此问题的记录有限"，而不是用你自己的知识填补。
""",
)

print("✅ Agentic RAG Agent 创建完成")

# ==================== RAGAS 评估 ====================
def run_ragas_evaluation():
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall

    # 1. 准备测试集（问题 + 标准答案）
    test_data = [
        {
            "question": "《大教学论》是谁写的？",
            "ground_truth": "《大教学论》是夸美纽斯写的。"
        },
        {
            "question": "苏格拉底提出了什么教学方法？",
            "ground_truth": "苏格拉底提出了产婆术，内容是通过问答引导学生自己发现真理。"
        },
        {
            "question": "杜威的教育主张是什么？",
            "ground_truth": "杜威的教育主张是实用主义教育，他主张“从做中学”，教育即生活、教育即生长。"
        },
        # 继续添加测试问题
    ]

    questions = []
    contexts = []
    answers = []
    ground_truths = []

    print("开始执行检索与生成...")
    for item in test_data:
        q = item["question"]
        gt = item["ground_truth"]

        # 检索
        docs = retrieve_documents(q, top_k=3)
        doc_contents = [doc["content"] for doc in docs]

        # 生成
        ans = generate_answer(q, doc_contents)

        questions.append(q)
        contexts.append(doc_contents)
        answers.append(ans)
        ground_truths.append(gt)

        print(f"✅ 问题: {q}")
        print(f"   检索到 {len(docs)} 个文档")
        print(f"   答案: {ans[:100]}...")
        print()

    # 2. 构建 Dataset
    dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truths": ground_truths
    })

    # 3. 运行评估
    print("开始 RAGAS 评估...")
    result = evaluate(
        dataset,
        metrics=[
            faithfulness,  # 忠实度：答案是否基于上下文，有无幻觉
            answer_relevancy,  # 答案相关性：答案是否回答了问题
            context_precision,  # 上下文精确率：检索到的文档有多少是相关的
            context_recall  # 上下文召回率：相关文档是否被检索到了
        ]
    )

    print("\n" + "=" * 50)
    print("RAGAS 评估结果：")
    print("=" * 50)
    print(result)
    return result

# 运行评估
run_ragas_evaluation()