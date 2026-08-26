# -*- coding: utf-8 -*-
"""
ragas_cn_judge.py  ——  建议代码参考（独立文件，不修改 1.py）

目标：
  1) 裁判/生成模型分离：把 evaluator_llm 从 deepseek-chat（与生成答案的模型相同）
     换成另一个独立模型，消除「自己给自己打分」的自夸偏差。
  2) Ragas 裁判 prompt 中文化：减小「中文内容 + 英文指令」带来的系统性低分。

适用版本：ragas 0.3.1（与你 1.py 一致）。

⚠️ 本文件是「参考代码」，不是能直接运行的评估脚本（需要你的 ragas 环境 + API key）。
   落地前请先跑最底部「Part 0 验证入口」确认属性名，再抄写。

—— 关于 prompt 属性名（已按你 `python ragas_cn_judge.py` 的实测输出核对）——
  * context_precision / context_recall / context_entity_recall
        -> 有命名属性 {name}_prompt，可直接改 .instruction          （方法 A）
  * faithfulness / noise_sensitivity
        -> 是两阶段 NLI：有 statement_generator_prompt +
           nli_statements_prompt，两个都要改 .instruction           （方法 C）
  * answer_relevancy
        -> 没有命名 prompt 属性，只能用 adapt_prompts(language="chinese")
           自动翻译（异步，需 llm）                                 （方法 B）
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextEntityRecall,
    NoiseSensitivity,
    ContextRecall,
)


# =====================================================================
# Part 1. 裁判 / 生成模型分离（确定性，必做）
# ---------------------------------------------------------------------
# 1.py 第 306 行生成答案用的是 deepseek-chat；
# 第 441 行 evaluator_llm 又用了 deepseek-chat —— 同一个模型既答题又打分，
# 会有自夸偏差（倾向于给自己高分）。这里换成另一家/另一个模型当裁判。
#
# 两个备选，二选一：
#   A) 通义千问 qwen-plus：中文指令遵循稳，且与 deepseek 不同源，偏差更小（推荐先试）
#   B) OpenAI gpt-4o-mini：通用能力强，对中文也还行
#
# 选 A 需要 DASHSCOPE_API_KEY；选 B 需要 OPENAI_API_KEY。
# temperature 一律设 0，保证打分可复现。
# =====================================================================
load_dotenv()
# —— 备选 A：qwen-plus（推荐）——
judge_llm = LangchainLLMWrapper(ChatOpenAI(
    model="qwen-plus",
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    temperature=0,
))

# —— 备选 B：gpt-4o-mini ——
# judge_llm = LangchainLLMWrapper(ChatOpenAI(
#     model="gpt-4o-mini",
#     api_key=os.getenv("OPENAI_API_KEY"),
#     temperature=0,
# ))

# 注意：evaluator_embeddings 沿用 1.py 第 448 行定义，这里不要重复创建。
#       （即：evaluator_embeddings = LangchainEmbeddingsWrapper(embeddings)）


# =====================================================================
# Part 2. Ragas 裁判 prompt 中文化（按指标分三类，已对齐 ragas 0.3.1）
# =====================================================================

CN_FAITHFULNESS = (
    "你是一个严格的中文评估员。给定「上下文」和「回答」，请把回答拆成若干条独立陈述，"
    "逐条判断该陈述能否从上下文中推断出来。\n"
    "规则：只依据给定的上下文，不得引入任何外部知识。\n"
    "先简要说明理由，再按 [陈述1] 是/否 [陈述2] 是/否 ... 的格式给出裁定。"
)

CN_CONTEXT_RECALL = (
    "给定「用户问题」「标准答案(reference)」和「检索到的上下文」，请判断："
    "标准答案中的关键信息，有多少能从检索到的上下文中找到。\n"
    "只依据检索到的上下文判断，不要使用外部知识。直接给出 0-1 之间的分数，无需解释。"
)

CN_ANSWER_RELEVANCY = (
    "给定「用户问题」和「回答」，请判断回答是否切题、是否直接回应了用户问题。"
    "若需要，可把回答改写成一个反向问题，再判断该反向问题与原问题的语义相关程度。"
    "先说明理由，再给出 0-1 之间的分数（越高越相关）。"
)

CN_CONTEXT_PRECISION = (
    "给定「用户问题」和「检索到的上下文」（已按相关性排序），请判断："
    "排在前面的上下文是否更相关、无关的噪声是否更少。直接给出 0-1 之间的分数，无需解释。"
)

CN_CONTEXT_ENTITY_RECALL = (
    "给定「标准答案(reference)」和「检索到的上下文」，请判断："
    "标准答案中出现的关键实体（人名、书名、概念等）是否能在检索上下文中找到。"
    "直接给出 0-1 之间的分数，无需解释。"
)

CN_NOISE_SENSITIVITY = (
    "给定「用户问题」和「检索到的上下文」，请判断："
    "检索到的上下文中是否含有与问题无关、会干扰生成的噪声内容。"
    "先说明理由，再给出 0-1 之间的分数（越低表示噪声越少、上下文越干净）。"
)


def _set_instruction(prompt_obj, cn_text, label):
    """尽量直接赋值 .instruction；失败就报错提示改用 adapt_prompts。"""
    try:
        prompt_obj.instruction = cn_text
    except (AttributeError, ValueError):
        raise AttributeError(
            f"{label} 的 prompt.instruction 无法直接赋值，请改用 adapt_prompts 方式"
        )


def apply_cn_prompts_inplace(metrics: dict):
    """
    就地把各指标的中文 instruction 写入。基于 ragas 0.3.1 实测属性名分三类处理：
      A) context_precision / context_recall / context_entity_recall
            -> 有命名属性 {name}_prompt，直接改 .instruction
      C) faithfulness / noise_sensitivity
            -> 两阶段 NLI：statement_generator_prompt + nli_statements_prompt 都改
      B) answer_relevancy
            -> 无命名 prompt 属性，跳过后用 localize_answer_relevancy() 异步中文化
    metrics: {名字: 指标实例}，同 1.py 第 520 行的 metrics 字典。
    """
    cn_map = {
        "context_precision": CN_CONTEXT_PRECISION,
        "context_recall": CN_CONTEXT_RECALL,
        # "context_entity_recall": CN_CONTEXT_ENTITY_RECALL,   # 步骤2：暂时回退英文，隔离格式问题
        "faithfulness": CN_FAITHFULNESS,
        # "noise_sensitivity": CN_NOISE_SENSITIVITY,           # 步骤2：暂时回退英文，隔离格式问题
        "answer_relevancy": CN_ANSWER_RELEVANCY,
    }
    for name, metric in metrics.items():
        cn_text = cn_map.get(name)
        if cn_text is None:
            continue
        # A) 三类 context 指标：命名 prompt 属性
        named = f"{name}_prompt"   # e.g. context_precision_prompt
        if hasattr(metric, named):
            _set_instruction(getattr(metric, named), cn_text, name)
            continue
        # C) 两阶段 NLI 指标
        if name in ("faithfulness", "noise_sensitivity"):
            for sub in ("statement_generator_prompt", "nli_statements_prompt"):
                if hasattr(metric, sub):
                    _set_instruction(getattr(metric, sub), cn_text, f"{name}.{sub}")
            continue
        # B) answer_relevancy 没有命名属性 -> 跳过，用异步 localize_answer_relevancy
        print(f"[跳过] {name} 无命名 prompt 属性，请用 localize_answer_relevancy() 异步中文化")


import asyncio

async def localize_answer_relevancy(metric, llm):
    """answer_relevancy 在 ragas 0.3.1 没有命名 prompt 属性，
    只能用 adapt_prompts 自动翻译成中文。返回中文化后的指标实例。"""
    adapted = await metric.adapt_prompts(language="chinese", llm=llm, adapt_instruction=True)
    metric.set_prompts(**adapted)
    return metric


# =====================================================================
# 落地到 1.py 的样子（替换第 441~526 行中 evaluator_llm / metrics 相关代码）
# ---------------------------------------------------------------------
# 前提：把本文件放在 1.py 同目录，或按需把下面逻辑直接内联进 1.py。
# =====================================================================
#
# from ragas_cn_judge import judge_llm, apply_cn_prompts_inplace, localize_answer_relevancy
#
# # 1) 裁判模型分离：把 evaluator_llm 换成 judge_llm（见 Part 1）
# evaluator_llm = judge_llm
#
# # 2) 构建指标（answer_relevancy 的 llm 用 judge_llm，embeddings 沿用 1.py 的）
# metrics = {
#     "faithfulness": Faithfulness(llm=judge_llm),
#     "answer_relevancy": AnswerRelevancy(llm=judge_llm, embeddings=evaluator_embeddings),
#     "context_precision": ContextPrecision(llm=judge_llm),
#     "context_recall": ContextRecall(llm=judge_llm),
#     "context_entity_recall": ContextEntityRecall(llm=judge_llm),
#     "noise_sensitivity": NoiseSensitivity(llm=judge_llm),
# }
# # 3) 中文化（除 answer_relevancy 外，直接赋值 .instruction）
# apply_cn_prompts_inplace(metrics)
# # 4) answer_relevancy 单独异步中文化（评估前、脚本顶层执行一次即可）
# asyncio.run(localize_answer_relevancy(metrics["answer_relevancy"], judge_llm))


# =====================================================================
# Part 0. 验证入口（直接 `python ragas_cn_judge.py` 即可运行）
# ---------------------------------------------------------------------
# 目的：在你这版 ragas 0.3.1 环境下，打印每个指标的 prompt 相关属性，
#       以及【每个命名 prompt 属性是否带有可赋值的 .instruction】。
#       这是落地前最后一道核对：确认属性名 + instruction 可写，才安全抄写。
# =====================================================================

if __name__ == "__main__":
    import ragas
    print("ragas version:", ragas.__version__)

    probe_specs = {
        "faithfulness": lambda: Faithfulness(llm=judge_llm),
        "answer_relevancy": lambda: AnswerRelevancy(llm=judge_llm),
        "context_precision": lambda: ContextPrecision(llm=judge_llm),
        "context_recall": lambda: ContextRecall(llm=judge_llm),
        "context_entity_recall": lambda: ContextEntityRecall(llm=judge_llm),
        "noise_sensitivity": lambda: NoiseSensitivity(llm=judge_llm),
    }
    for name, builder in probe_specs.items():
        try:
            m = builder()
        except Exception as e:
            print(f"\n[{name}] 构造失败: {e}")
            continue
        prompt_attrs = [a for a in dir(m) if "prompt" in a.lower()]
        print(f"\n[{name}] prompt 相关属性: {prompt_attrs}")
        # 逐个「命名 prompt 属性」（排除 mixin 方法），看 instruction 是否可读
        for attr in prompt_attrs:
            if attr.startswith("_") or attr in (
                "get_prompts", "set_prompts", "load_prompts",
                "save_prompts", "adapt_prompts",
            ):
                continue
            obj = getattr(m, attr, None)
            if obj is None:
                continue
            has_instr = hasattr(obj, "instruction")
            instr = str(getattr(obj, "instruction", ""))
            print(f"   ▸ {attr}: instruction={'有' if has_instr else '无'} | 前40字={instr[:40]!r}")
