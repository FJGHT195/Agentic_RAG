# Agentic RAG · 中文知识库问答与自动化评估系统

> 面向中文垂直知识库（思想家 / 著作类文档）的 Agentic RAG 问答系统，配套一套基于 Ragas 的自动化评估体系——让「检索是否找对材料、回答是否忠于材料」从感觉变成可复现的数据。

## 为什么做这个

朴素 RAG 的痛点：检索是否找对、回答是否忠于材料，难以量化，优化只能凭感觉调参。本项目做了两件事：

1. 让**模型自主判断检索时机**（是否检索、检索几次由模型决定，而非每次强制先检索）；
2. 搭一套可复现的评估体系，让每一次改动都有数据支撑。

## 核心特性

- **Agentic 检索自治**：事实题引导调工具取依据，闲聊 / 超纲题直接作答，未检索到依据时如实说明。
- **混合检索链路**：FAISS 稠密向量 + BM25 稀疏检索 + RRF 倒数排名融合 + CrossEncoder 重排序。
- **RAG 自动化评估**：基于 Ragas，裁判模型与生成模型分离、裁判 prompt 中文化，多维度可复现评测。
- **指标异常诊断**：独立诊断脚本，定位检索、重排、评估数据管道等环节的异常。

## 技术架构

```
查询 ─┬─► FAISS 稠密向量 ─┐
      │                  ├─► RRF 倒数排名融合 ─► CrossEncoder 重排 ─► 保序去重(contexts_store) ─► LLM
      └─► BM25 稀疏检索 ─┘

问题 ─► 模型判断是否检索 ─► (可选)检索 ─► 组装上下文 ─► 生成答案
```

- 生成模型：DeepSeek（`deepseek-chat`）
- 嵌入模型：`text-embedding-v3`（DashScope）
- 评估 / 裁判模型：通义千问 `qwen-plus`（与生成模型不同源，降低自夸偏差）
- 中文分词：pkuseg（BM25 检索用词粒切分）

## 项目结构

```
Agentic_RAG/
├── 1.py                      # 问答系统主入口（CLI 交互 + 索引构建）
├── diagnose_retrieval.py     # 检索链路诊断脚本
├── diagnose_entity_recall.py # 实体召回诊断（复现 Ragas 实体抽取逻辑）
├── Project_ragas.py          # Ragas 评估：生成 / 评估模型配置
├── ragas_cn_judge.py         # 中文裁判 prompt 本地化 + 裁判 / 生成分离
├── pyproject.toml            # uv 依赖管理（已锁定版本）
├── requirements.txt
├── uv.lock
├── resources/
│   └── BOOK.md               # 示例知识库文档（Markdown，已随仓库提交）
├── src/agentic_rag/          # 包结构
├── db/                       # 运行时索引（BM25 持久化，已被 .gitignore 忽略）
└── experiments/              # 实验产物
```

## 环境要求

- Python 3.12
- 包管理：`uv`（推荐，已锁版本）或 `pip`
- 依赖：已含 `faiss-cpu`（稠密向量）、`bm25s`（稀疏检索）、`pkuseg`（中文分词）
- API Key：通义千问 DashScope（`DASHSCOPE_API_KEY`）、DeepSeek（`DEEPSEEK_API_KEY`）

## 快速开始

```bash
# 1. 克隆
git clone <你的仓库地址>
cd Agentic_RAG

# 2. 安装依赖（二选一）
uv sync                        # 推荐，复现锁定版本（含 faiss-cpu）
pip install -r requirements.txt

# 3. 配置环境变量：在项目根创建 .env（该文件已被 .gitignore 忽略，不会上传）
DASHSCOPE_API_KEY=你的通义千问APIKey
DEEPSEEK_API_KEY=你的DeepSeekAPIKey

# 4. 知识库已包含示例 resources/BOOK.md，无需额外准备
#    （想用自己的知识库，直接替换该文件内容即可，见下文「知识库文档」）

# 5. 启动问答：首次运行会自动构建 FAISS + BM25 索引，随后进入交互问答
python 1.py
```

## 知识库文档

- **位置**：`resources/BOOK.md`（仓库已包含一份示例）。
- **格式**：Markdown，按空行（`\n\n`）分隔每一个条目，每个条目作为一个独立检索片段；条目内部可用 `RecursiveCharacterTextSplitter`（chunk_size=300，chunk_overlap=20）进一步切分。
- **加载方式**：运行 `python 1.py` 时自动读取、切分、构建索引，**无需单独的建索引命令**。
- **换成你自己的知识库**：直接把 `resources/BOOK.md` 替换为你的 Markdown 文档（保持「空行分隔条目」的格式），重新运行 `python 1.py` 即可。文档内容不会上传到任何模型厂商，仅在本地用于检索。

## 索引构建说明

索引在 `python 1.py` 启动时自动构建，没有独立脚本：

- **稠密向量（FAISS）**：用 `text-embedding-v3` 生成嵌入，运行时在内存中 `FAISS.from_documents(...)` 构建，不落盘。
- **稀疏检索（BM25）**：`bm25s` 实现，中文以 `pkuseg` 分词，索引持久化到 `./db/my_index2.bm25`（该目录已被 `.gitignore` 忽略）。注意 `1.py` 顶层会在每次运行时先删除旧 BM25 索引再重建——这是预期行为，便于知识库更新后立即生效。
- **融合与重排**：稠密 / 稀疏结果经 RRF 倒数排名融合，再用 CrossEncoder（`bge-reranker-v2-m3`）重排序，最后保序去重后送入 LLM。

## 评估与诊断

```bash
python diagnose_retrieval.py       # 检索链路诊断
python diagnose_entity_recall.py   # 实体召回诊断（识别 context_entity_recall 0 分假象）
python Project_ragas.py            # 运行 Ragas 多维度评估
python ragas_cn_judge.py           # 中文裁判 prompt + 裁判 / 生成模型分离评估
```

## 成果与诊断案例

- 相关材料 top-1 命中率 **100%**（6/6 测试 query，将 Qwen3-Reranker-0.6B 换为 BAAI/bge-reranker-v2-m3 后）。
- 上下文精度指标 `context_precision` 由 **0.2 提升至 1.0**。

**两个值得说的诊断案例：**

1. *context_precision 虚低*：诊断发现 `contexts_store` 用 `list(set())` 做去重时，丢弃了检索返回的相关性顺序，导致传入 LLM 的上下文顺序错乱、指标被虚低评估。修复（保序去重）后 0.2 → 1.0。
2. *context_entity_recall = 0 假象*：复现 Ragas 实体抽取逻辑，定位为中文书名实体抽取的抖动导致 0/0 假象，将该指标移出评估集。

## 已知注意事项

- `pyproject.toml` 的 `[tool.uv.sources]` 中 `torch` / `torchvision` 通过**本地绝对路径**引用（`D:/Edge/...`）。在其他环境执行 `uv sync` 前，需改回 PyPI 源或对应 wheel 路径。
- BM25 索引每次运行会删除重建（见 `1.py` 顶层清理逻辑），属预期行为；稠密向量（FAISS）为内存构建，不持久化。

## License

[待定，如 MIT]

