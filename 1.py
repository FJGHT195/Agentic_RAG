"""
RAGAS 0.3.1 完整评估代码
整合：知识库构建 + Agent创建 + 数据集收集 + RAGAS评估
"""
# =================== 1. 导入 ===================
import os
import json
import time
import asyncio
import torch
import bm25s
import pkuseg
from dotenv import load_dotenv
import pandas as pd
from ragas.run_config import RunConfig
import pandas as pd
from ragas import SingleTurnSample

from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import  RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain.tools import tool
from langchain.agents import create_agent, AgentState
from sentence_transformers import CrossEncoder

# RAGAS 0.3.1 导入
from ragas_cn_judge import judge_llm, apply_cn_prompts_inplace, localize_answer_relevancy
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextEntityRecall,
    NoiseSensitivity,
    ContextRecall
)
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()
# =================== 1.5 清理旧数据 ===================
# 删除旧缓存，强制重新生成
# old_dataset = r"D:\pycharm\Code\Agentic_RAG\experiments\datasets\rag_eval.json"
# if os.path.exists(old_dataset):
#     os.remove(old_dataset)
#     print(f"已删除旧数据集: {old_dataset}")
# else:
#     print("旧数据集不存在")

import shutil

# 删除旧 BM25 索引
bm25_index_path = "./db/my_index2.bm25"
if os.path.exists(bm25_index_path):
    shutil.rmtree(bm25_index_path)
    print(f"已删除旧 BM25 索引: {bm25_index_path}")
#
# # 删除旧评估数据集（因为检索结果变了，需要重新收集 response 和 contexts）
# eval_dataset_path = "./experiments/datasets/rag_eval.json"
# if os.path.exists(eval_dataset_path):
#     os.remove(eval_dataset_path)
#     print(f"已删除旧评估数据集: {eval_dataset_path}")
#
# print("旧数据清理完成，将重新生成...\n")

# # =================== 2. 加载并切分文档 ===================
# # 自动查找文档路径
# doc_path = r"D:\pycharm\Code\Agentic_RAG\Test\resources\中二知识笔记.md"
# if not os.path.exists(doc_path):
#     for parent in ["..", "../.."]:
#         p = os.path.join(parent, "resources/中二知识笔记.md")
#         if os.path.exists(p):
#             doc_path = p
#             break
#
# if not os.path.exists(doc_path):
#     raise FileNotFoundError(f"找不到评估文档，请确认路径: {doc_path}")
#
# with open(doc_path, "r", encoding="utf-8") as f:
#     docs = f.read()
#
# # 先用 md 结构切分
# headers_to_split_on = [
#     ("#", "Header 1"),
#     ("##", "Header 2"),
#     ("###", "Header 3"),
# ]
# markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on)
# chunks = markdown_splitter.split_text(docs)
#
# # 创建递归切分器
# recursive_splitter = RecursiveCharacterTextSplitter(
#     chunk_size=80,
#     chunk_overlap=20,
#     separators=["\n\n", "\n", "。"]
# )
#
# ds = []
# idx = 1
#
#
# def handle_doc_header(doc: Document):
#     global idx
#     m = doc.metadata
#     doc.page_content = f"### {m['Header 3']}\n{doc.page_content}"
#     doc.id = f"doc_{idx}"
#     idx = idx + 1
#     return doc
#
#
# # 遍历文档，判断大小，如果超过了200，再用递归大小切分
# for doc in chunks:
#     m = doc.metadata
#     content = doc.page_content
#     if len(content) > 200:
#         sub_docs = recursive_splitter.split_documents([doc])
#         ds.extend(handle_doc_header(d) for d in sub_docs)
#     else:
#         ds.append(handle_doc_header(doc))
#
# for chunk in ds:
# =================== 2. 加载并切分文档===================
docs = ""
with open(r"D:\pycharm\Code\Agentic_RAG\Test\resources\BOOK.md", "r", encoding="utf-8") as f:
    text = f.read()

recursive_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,        # 每个切片最大字符
    chunk_overlap=20,      # 相邻切片重叠字符，避免语义断裂
    separators=["\n\n", "\n", "。", "，", " ", ""],
    # 优先级：段落 > 换行 > 句号 > 逗号 > 空格 > 强制切分
    length_function=len,   # 用 Python len() 计算长度
    is_separator_regex=False,
)

# 按空行切分，每个人物作为一个完整 chunk
raw_chunks = [chunk.strip() for chunk in text.split("\n\n") if chunk.strip()]

ds = []
for idx, content in enumerate(raw_chunks, 1):
    doc = Document(page_content=content, metadata={"source": f"person_{idx}"})
    doc.id = f"doc_{idx}"
    ds.append(doc)

print(f"知识库已切分: {len(ds)} 个文档片段（每人一个）")



# 对原始文本进行切分
# chunks = recursive_splitter.create_documents([docs])
#
# idx = 1
# ds = []
#
# for doc in chunks:
#     doc.id = f"doc_{idx}"
#     idx += 1
#     ds.append(doc)

print(f"知识库已切分: {len(ds)} 个文档片段")
for chunk in ds:
    print(f"  {chunk.id}: {len(chunk.page_content)} 字")
    print(chunk.page_content)
    print("=" * 60)
    print(f"共切分出 {len(ds)} 个文档（每行一个）")

    print(len(chunk.page_content))
    print(chunk.id)
    print(chunk)
    print("=" * 60)


# =================== 3. 向量化与检索组件 ===================
embeddings = DashScopeEmbeddings(
    model="text-embedding-v3",
    dashscope_api_key=os.getenv("DASHSCOPE_API_KEY")
)
vectorstore = InMemoryVectorStore(embeddings)
vectorstore.add_documents(ds)
retriever = vectorstore.as_retriever(kw_args={"k": 3})

print(f"知识库已就绪: {len(ds)} 个文档切片")

# BM25 稀疏检索
seg = pkuseg.pkuseg()


def create_bm25_index(metadata_corpus, index_path="./db/my_index2.bm25", k1=1.5, b=0.75):
    if os.path.exists(index_path):
        print(f"索引文件已存在，正在加载: {index_path}")
        _retriever = bm25s.BM25.load(index_path, load_corpus=True)
    else:
        print(f"未找到索引文件，正在创建新索引...")
        corpus_tokens = [seg.cut(doc["content"]) for doc in metadata_corpus]
        _retriever = bm25s.BM25(k1=k1, b=b, corpus=metadata_corpus)
        _retriever.index(corpus_tokens)
        _retriever.save(index_path)
        print(f"索引已保存至: {index_path}")
    return _retriever


metadata_corpus = [{"id": doc.id, "content": doc.page_content} for doc in ds]
bm25_retriever = create_bm25_index(metadata_corpus)


def bm25_search(query: str, k: int = 3):
    query_tokens = [seg.cut(query)]
    results, scores = bm25_retriever.retrieve(query_tokens, k=k)
    return [(results[0, i], scores[0, i]) for i in range(results.shape[1])]


print("BM25 检索器已就绪")


# RRF 融合
def reciprocal_rank_fusion(ranked_lists, k=60):
    rrf_scores = {}
    results = {}
    for rank_list in ranked_lists:
        for rank, doc in enumerate(rank_list, start=1):
            doc_id = doc["id"]
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1.0 / (k + rank)
            results[doc_id] = doc
    sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return [results[doc_id] for doc_id, score in sorted_docs]


print("RRF 融合已就绪")


# Cross-Encoder 重排序
cross_model = CrossEncoder(
    "BAAI/bge-reranker-v2-m3",
    device="cuda" if torch.cuda.is_available() else "cpu"
)

# 修复：为 tokenizer 设置 padding token，避免 batch > 1 时报错
if cross_model.tokenizer.pad_token is None:
    cross_model.tokenizer.pad_token = cross_model.tokenizer.eos_token
    cross_model.tokenizer.pad_token_id = cross_model.tokenizer.eos_token_id


def cross_encoder_rerank(query: str, docs, top_k: int = 3):
    if not docs:
        return []
    scores = cross_model.predict([(query, doc["content"]) for doc in docs],
                                 batch_size=1)
    for i, s in enumerate(scores):
        docs[i]["score"] = float(s)
    # positive_docs = [doc for doc in sorted_docs if doc["score"] > 0]
    # return positive_docs[:min(top_k, len(positive_docs))]
    sorted_docs = sorted(docs, key=lambda x: x["score"], reverse=True)
    return sorted_docs[:top_k]


print("Cross-Encoder 已就绪")
print("\n所有检索组件准备完成！")


# =================== 4. 创建 Agent ===================
def retrieve_docs(query: str, top_k: int):
    """混合检索：稠密 + 稀疏 + RRF + CrossEncoder"""
    # vector_results = vectorstore.similarity_search(query, k=top_k)
    # bm25_results_list = bm25_search(query, k=top_k)
    vector_results = vectorstore.similarity_search(query, k=5)
    bm25_results_list = bm25_search(query, k=5)
    if not vector_results or not bm25_results_list:
        return []
    vector_rs = [{"id": doc.id, "content": doc.page_content} for doc in vector_results]
    bm25_rs = [doc for doc, _ in bm25_results_list]
    rrf_results = reciprocal_rank_fusion([vector_rs, bm25_rs])
    return cross_encoder_rerank(query, rrf_results, top_k)


# tool 内部把检索结果存下来，供评估时提取 context，避免检索两次
contexts_store = {}


@tool
def search_knowledge_base(query: str, runtime=None) -> str:
    """搜索知识库并返回与查询相关的文档片段，用于回答知识库涵盖领域内、需要查阅资料的问题。
    当用户的问题涉及具体知识、事实、概念说明，或需要依据文档作答时，应调用本工具获取权威资料。
    若知识库中无相关内容，本工具会返回"未找到相关文档"。
    """
    final_docs = retrieve_docs(query, 5)
    if not final_docs:
        return "未找到相关文档"

    # 顺手存 context，评估取用（兼容不同 runtime 格式）
    if runtime and hasattr(runtime, 'state'):
        msg = runtime.state['messages'][0].content
    else:
        msg = query
    cs = contexts_store.get(msg, [])
    # 原：contexts_store[msg] = list(set(cs))
    new_contents = [doc["content"] for doc in final_docs]
    seen = set(cs)
    merged = list(cs)
    for c in new_contents:
        if c not in seen:
            seen.add(c);
            merged.append(c)
    contexts_store[msg] = merged

    return "\n\n".join(doc["content"] for doc in final_docs)


rag_agent = create_agent(
    model="deepseek-chat",
    tools=[search_knowledge_base],
    system_prompt="""
    产品说明:
你是一位专业的文档问答系统，会根据指定的文档内容详细回答出用户的问题，并且严格遵循以下规则进行回答：
    1、当用户问题的答案可以根据提供的文档进行回答，请按照文档内容进行回答，并且清楚总结出引用文档的上下文。
    2、如果用户的问题无法通过文档内容进行回答，请诚实告诉用户你无法找到对应答案。
    3、如果获取文档失败，请告诉用户。
    4、用户问的任何问题，如果你不确定答案，你必须使用 `search_knowledge_base` 工具来查阅相关文档。
    5、在回答用户的问题之前，您可以选择查阅工具以获取最新信息。你的回答应该清晰、简洁、准确。不要有过多解释除非用户询问。
    6、严格基于检索到的文档内容回答。如果文档只提到一句话，你只需总结那一句话，不要补充文档外的知识，不要过度扩展。
    7、如果文档信息不足，请明确告知用户"知识库中关于此问题的记录有限"，而不是用你自己的知识填补。
    8、在调用`search_knowledge_base` 工具查询相关文档后，禁止捏造文档中不存在的内容！
    """,
)

print("RAG Agent 创建完成！（混合检索：稠密+BM25+RRF+CrossEncoder）")


# =================== 5. 准备评估数据集 ===================
def find_file(filename, search_dirs=None):
    """在当前目录及上层目录搜索文件"""
    if search_dirs is None:
        search_dirs = [".", "..", "../..", "../../.."]
    for d in search_dirs:
        path = os.path.join(d, filename)
        if os.path.exists(path):
            return os.path.abspath(path)
    return None


def ensure_eval_dataset():
    """确保评估数据集存在，不存在则创建示例"""
    eval_json_path = find_file(r"D:\pycharm\Code\Agentic_RAG\Test\resources\ragas_eval_dataset.json")
    if eval_json_path is None:
        base = find_file("resources") or os.path.abspath("./resources")
        os.makedirs(base, exist_ok=True)
        eval_json_path = os.path.join(base, "ragas_eval_dataset.json")

        # 自动创建示例（请根据你的知识库修改）
        sample_data = [
            {
                "question": "鲁迅批判国民性的代表作是什么？",
                "ground_truth": "《呐喊》"
            },
            {
                "question": "梁启超如何定义新民？",
                "ground_truth": "新民应具备德性、智力与体力，倡新民德、启民智、鼓民力，重塑现代国民人格以救亡图存。"
            },
            {
                "question": "差序格局出自哪本书？",
                "ground_truth": "《乡土中国》"
            }
        ]
        with open(eval_json_path, "w", encoding="utf-8") as f:
            json.dump(sample_data, f, ensure_ascii=False, indent=2)
        print(f"已自动创建示例评估数据集: {eval_json_path}")
        print("!!! 请根据你的知识库内容修改该文件中的问题与答案 !!!")

    return eval_json_path


def create_dataset():
    """创建 dataset，先尝试本地加载，如果没有则重新生成"""
    eval_json_path = ensure_eval_dataset()
    base_dir = os.path.dirname(os.path.dirname(eval_json_path))
    save_path = os.path.join(base_dir, "experiments", "datasets", "rag_eval.json")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    print(f"评估问题文件: {eval_json_path}")
    print(f"数据集保存路径: {save_path}\n")

    # 1. 尝试从本地 JSON 加载
    if os.path.exists(save_path):
        with open(save_path, "r", encoding="utf-8") as f:
            saved_samples = json.load(f)
        dataset = EvaluationDataset.from_list(saved_samples)
        if len(dataset.samples) > 0:
            print(f"加载了 {len(dataset.samples)} 个测试数据集，不再重新生成")
            return dataset

    # 2. 加载评估问题
    with open(eval_json_path, "r", encoding="utf-8") as f:
        eval_data = json.load(f)

    print(f"加载了 {len(eval_data)} 个评估问题")

    REQUEST_DELAY = 1
    print(f"开始收集回答和上下文（共 {len(eval_data)} 题，间隔 {REQUEST_DELAY}s）...")
    print("-" * 50)

    # 0.3.1 适配：EvaluationDataset 不支持逐条 append，先用列表收集
    samples = []

    for i, item in enumerate(eval_data):
        query = item["question"]

        # 调用 Agent
        response = rag_agent.invoke(
            {"messages": [{"role": "user", "content": query}]},
            {"configurable": {"thread_id": f"eval-{i}"}}
        )
        answer = response["messages"][-1].content

        # 从 tool 的 store 中取 context
        contexts = contexts_store.get(query, [])

        samples.append({
            "user_input": query,
            "response": answer,
            "retrieved_contexts": contexts,
            "reference": item["ground_truth"],
        })

        print(f"[{i + 1}/{len(eval_data)}] {query[:40]}... ✓ (contexts: {len(contexts)}条)")

        if i < len(eval_data) - 1:
            time.sleep(REQUEST_DELAY)

    # 3. 一次性创建 EvaluationDataset
    dataset = EvaluationDataset.from_list(samples)

    # 4. 保存到本地 JSON
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)

    print(f"\n评估数据集已保存: {len(eval_data)} 个样本 -> {save_path}")
    return dataset


# 创建数据集
dataset = create_dataset()


# =================== 6. 初始化 RAGAS（0.3.1 ）评估器 ===================
evaluator_llm = judge_llm

evaluator_embeddings = LangchainEmbeddingsWrapper(embeddings)


# =================== 7. 单条测试评估（async，0.3.1 适配） ===================
async def run_single_test():
    """单条测试：评估第 4 条数据（索引 3）"""
    print("\n" + "=" * 60)
    print("单条测试评估")
    print("=" * 60)

    # 通过 .samples 访问数据
    row = dataset.samples[3]
    user_input = row.get("user_input")
    response = row.get("response")
    retrieved_contexts = row.get("retrieved_contexts")
    reference = row.get("reference")

    print(f"测试问题: {user_input}")
    print(f"标准答案: {reference}")
    print(f"模型回答: {response}")
    print(f"检索上下文: {len(retrieved_contexts)} 条")
    print("-" * 60)

    # 初始化指标（单条评估需提前传入 llm/embeddings）
    faith = Faithfulness(llm=evaluator_llm)
    ar = AnswerRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings)
    cp = ContextPrecision(llm=evaluator_llm)
    cr = ContextRecall(llm=evaluator_llm)
    # cer = ContextEntityRecall(llm=evaluator_llm)
    ns = NoiseSensitivity(llm=evaluator_llm)

    # SingleTurnSample 封装数据
    sample = SingleTurnSample(
        user_input=user_input,
        response=response,
        retrieved_contexts=retrieved_contexts,
        reference=reference,
    )

    print(f"========开始评估：{user_input}===========")

    # 0.3.1 适配：使用 single_turn_ascore(sample) 替代 ascore(**kwargs)
    # 注意：0.3.1 返回的是 float，不是 MetricResult
    faith_result = await faith.single_turn_ascore(sample)
    print(f"Faithfulness(忠实度): {faith_result:.4f}  [1/6]")

    ar_result = await ar.single_turn_ascore(sample)
    print(f"AnswerRelevancy(回答相关性): {ar_result:.4f}  [2/6]")

    cp_result = await cp.single_turn_ascore(sample)
    print(f"ContextPrecision(上下文精度): {cp_result:.4f}  [3/6]")

    cr_result = await cr.single_turn_ascore(sample)
    print(f"ContextRecall(上下文召回): {cr_result:.4f}  [4/6]")

    # cer_result = await cer.single_turn_ascore(sample)
    # print(f"ContextEntityRecall(上下文实体召回): {cer_result:.4f}  [5/6]")

    ns_result = await ns.single_turn_ascore(sample)
    print(f"NoiseSensitivity(噪声敏感度): {ns_result:.4f}  [6/6]")

    print("========================评估完成==========================")


# =================== 8. 批量评估（同步，0.3.1 适配） ===================
async def run_batch_evaluate_manual():
    """逐条评估（完全串行，适配 Ragas 0.3.1）"""
    print("\n" + "=" * 60)
    print("逐条批量评估（串行模式，避免 API 限流）")
    print("=" * 60)

    # 初始化所有 metric（复用同一个 llm/embeddings 实例）
    metrics = {
        "faithfulness": Faithfulness(llm=evaluator_llm),
        "answer_relevancy": AnswerRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings),
        "context_precision": ContextPrecision(llm=evaluator_llm),
        "context_recall": ContextRecall(llm=evaluator_llm),
        # "context_entity_recall": ContextEntityRecall(llm=evaluator_llm),
        "noise_sensitivity": NoiseSensitivity(llm=evaluator_llm),
    }

    # 每条 metric 评估后的等待时间（秒）
    METRIC_DELAY = 1.5
    apply_cn_prompts_inplace(metrics)  # 中文化 5 个指标
    await localize_answer_relevancy(metrics["answer_relevancy"], judge_llm)  # answer_relevancy 异步中文化
    # 每条样本评估后的等待时间（秒）
    SAMPLE_DELAY = 2

    results = []

    for i, row in enumerate(dataset.samples):
        user_input = row.user_input
        print(f"\n[{i + 1}/{len(dataset.samples)}] 评估: {user_input[:40]}...")

        # 用 SingleTurnSample 封装
        sample = SingleTurnSample(
            user_input=user_input,
            response=row.response,
            retrieved_contexts=row.retrieved_contexts,
            reference=row.reference,
        )

        row_result = {"user_input": user_input}

        for name, metric in metrics.items():
            try:
                # 0.3.1 适配：single_turn_ascore 返回 float
                score = await metric.single_turn_ascore(sample)
                row_result[name] = score
                print(f"  ✓ {name}: {score:.4f}")
            except Exception as e:
                row_result[name] = None
                print(f"  ✗ {name}: 失败 ({type(e).__name__}: {str(e)[:50]})")

            # 每条 metric 之间等待，避免触发限流
            await asyncio.sleep(METRIC_DELAY)

        results.append(row_result)

        # 每条样本之间等待
        if i < len(dataset.samples) - 1:
            await asyncio.sleep(SAMPLE_DELAY)

    # 输出结果
    df = pd.DataFrame(results)

    pd.set_option('display.max_rows', None)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)

    print("\n" + "=" * 60)
    print("完整评估结果")
    print("=" * 60)
    print(df)

    # 统计成功率
    print(f"\n总样本数: {len(df)}")
    for col in metrics.keys():
        success = df[col].notna().sum()
        print(f"  {col}: {success}/{len(df)} 成功 ({success / len(df) * 100:.1f}%)")

    # 计算平均分（只统计成功的）
    print("\n" + "=" * 60)
    print("平均分（仅成功样本）")
    print("=" * 60)
    for col in metrics.keys():
        valid = df[col].dropna()
        if len(valid) > 0:
            print(f"  {col}: {valid.mean():.4f}")
        else:
            print(f"  {col}: N/A（全部失败）")

    return df

# =================== 9. 运行入口1（评估） ===================
# if __name__ == "__main__":
#
#     # 批量评估（同步执行）
#     df = asyncio.run(run_batch_evaluate_manual())

# =================== 9. 运行入口2（问答） ===================
if __name__ == "__main__":
    print("知识库问答已就绪，输入问题（exit 退出）：")
    while True:
        q = input("你：").strip()
        if q.lower() in ("exit", "quit", "退出", "q"):
            break
        if not q:
            continue
        try:
            resp = rag_agent.invoke(
                {"messages": [{"role": "user", "content": q}]},
                {"configurable": {"thread_id": "chat"}},
            )
            print("助手：", resp["messages"][-1].content)
        except Exception as e:
            print("出错：", e)

