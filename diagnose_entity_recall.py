"""
diagnose_entity_recall.py  (独立诊断脚本，不改动 1.py / ragas_cn_judge.py)

目的：复现 ragas context_entity_recall 的内部两步，看清它为什么给 0。
  ragas 的真实算法：
    1) 用 LLM 从「标准答案(reference)」抽实体 -> 集合 RE
    2) 用 LLM 从「检索到的材料(retrieved_contexts)」抽实体 -> 集合 RCE
    3) 分数 = |RE ∩ RCE| / |RE|   (分母为空时 ragas 加 epsilon，结果≈0)

核心怀疑：你的标准答案太短(只是书名如「《呐喊》」)，
LLM 的"实体抽取"步骤对这么短的中文标题抽得不稳定，
RE 经常为空 -> 分数直接=0。这不代表检索失败(检索已由 context_recall=1.0 证明 OK)。

运行：
  cd D:/pycharm/Code/Agentic_RAG
  python diagnose_entity_recall.py
"""
import asyncio
import json
import os
import re

# 直接复刻 ragas_cn_judge.py 里 judge_llm 底层的 ChatOpenAI 配置，
# 自己持有这个对象、直接 .ainvoke —— 不依赖 LangchainLLMWrapper 的内部方法
# （你的 ragas 版本里它没有 .ainvoke，这是上轮报错的根因）。
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()
chat = ChatOpenAI(
    model="qwen-plus",
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    temperature=0,
)

# 透明可控的实体抽取指令，不依赖 ragas 内部 prompt 版本差异
EXTRACT_SYS = (
    "你是一个中文命名实体抽取器。请从给定文本中抽取所有专有名词实体，"
    "包括：人名、书名(含《》)、概念名、地名、机构名。保留原文写法(含书名号)。"
    "只输出 JSON 数组，例如 [\"鲁迅\",\"《呐喊》\"]，不要任何解释。"
)


def _parse_list(text):
    try:
        arr = json.loads(text)
        if isinstance(arr, list):
            return [str(x).strip() for x in arr if str(x).strip()]
    except Exception:
        pass
    # 兜底：抓书名号内容和引号内容
    found = re.findall(r"《[^》]*》", text)
    found += re.findall(r"[\"\"'][^\"\"']*[\"\"']", text)
    return [x.strip("\"' ") for x in found if x.strip("\"' ")]


async def extract_entities(text):
    if not text or not text.strip():
        return []
    resp = await chat.ainvoke([
        {"role": "system", "content": EXTRACT_SYS},
        {"role": "user", "content": text},
    ])
    content = resp.content if hasattr(resp, "content") else str(resp)
    return _parse_list(content)


async def main():
    F = "D:/pycharm/Code/Agentic_RAG/Test/experiments/datasets/rag_eval.json"
    if not os.path.exists(F):
        print("找不到 rag_eval.json，请先跑一次 1.py 生成它")
        return
    d = json.load(open(F, encoding="utf-8"))
    if isinstance(d, dict):
        d = d.get("samples", d.get("data", [d]))
    for i in range(min(3, len(d))):
        s = d[i]
        q = s.get("user_input")
        ref = s.get("reference") or ""
        ctx = "\n".join(s.get("retrieved_contexts", []))
        print("\n" + "=" * 60)
        print("Q  :", q)
        print("REF:", repr(ref))
        RE = await extract_entities(ref)
        RCE = await extract_entities(ctx)
        inter = list(dict.fromkeys([e for e in RE if e in RCE] + [e for e in RCE if e in RE]))
        denom = max(len(RE), 1)
        print("  RE (从标准答案抽取):", RE)
        print("  RCE(从材料抽取)    :", RCE)
        print("  交集:", inter, "| RE 数量:", len(RE))
        print("  >>> 预测 context_entity_recall ≈", round(len(inter) / denom, 4))
    print("\n提示：若 RE 为空([])，说明『实体抽取』从这么短的标准答案里没抽出东西 ->")
    print("      分数公式变 0/0 ≈ 0，这就是你看到的 0，与检索质量无关。")


if __name__ == "__main__":
    asyncio.run(main())
