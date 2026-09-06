"""标定记忆系统的三个阈值：用真实的嵌入模型算几组句子对的余弦相似度，看分布。

用法（项目根目录）：python scripts/calibrate_memory.py

四组句子对分别对应四个决定：
  同一件事的不同说法  -> duplicate_threshold 应低于这组的最小值
  同一话题但不同事实  -> update_threshold 应高于这组的大部分（否则"海鲜过敏"会把"花生过敏"替换掉）
  完全无关            -> 都应远低于 update_threshold
  问题 vs 记忆         -> retrieval_min_score 应落在"相关"和"无关"两簇之间
换了嵌入模型就重新跑一遍，阈值写回 configs/memory.yaml。
"""

import asyncio
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from amiya.config import load_settings          # noqa: E402
from amiya.llm.siliconflow import SiliconFlowClient  # noqa: E402

GROUPS = {
    "同一件事的不同说法（去重：应判为同一条）": [
        ("博士对花生过敏", "博士花生过敏"),
        ("博士喜欢喝冰美式", "博士爱喝冰美式"),
        ("博士每天早上喝一杯冰美式", "博士早上都要来一杯冰美式"),
        ("博士下周三要交项目报告", "博士的项目报告下周三截止"),
        ("博士养了一只叫小橘的猫", "博士的猫叫小橘"),
        ("博士晚上十一点后才开始工作", "博士习惯深夜工作"),
        ("博士最喜欢的饮料是冰美式，每天早上都要喝一杯", "博士每天早上都要喝一杯冰美式"),
    ],
    "同一话题但不同事实（应保留为两条，或以新的替换旧的）": [
        ("博士喜欢喝咖啡", "博士现在改喝茶了"),
        ("博士对花生过敏", "博士对海鲜过敏"),
        ("博士下周三要交报告", "博士下周五要开会"),
        ("博士的猫叫小橘", "博士的狗叫大黄"),
        ("博士早上喝冰美式", "博士晚上喝热牛奶"),
        ("博士住在上海", "博士住在杭州"),
    ],
    "完全无关（应远低于所有阈值）": [
        ("博士对花生过敏", "博士下周三要交报告"),
        ("博士喜欢喝咖啡", "博士的猫叫小橘"),
        ("博士习惯深夜工作", "博士对海鲜过敏"),
        ("博士住在上海", "博士每天早上喝冰美式"),
    ],
    "问题 vs 相关记忆（检索：应高于 retrieval_min_score）": [
        ("我能吃花生酱吗", "博士对花生过敏"),
        ("早上喝点什么好", "博士每天早上喝一杯冰美式"),
        ("最近有什么要紧事", "博士下周三要交项目报告"),
        ("我家猫叫什么来着", "博士的猫叫小橘"),
        ("你记得我哪些事", "博士对花生过敏"),
    ],
    "问题 vs 无关记忆（检索：应低于 retrieval_min_score）": [
        ("今天天气怎么样", "博士对花生过敏"),
        ("帮我建个文件", "博士喜欢喝咖啡"),
        ("现在几点了", "博士下周三要交项目报告"),
        ("讲个笑话", "博士的猫叫小橘"),
    ],
}


async def main() -> None:
    settings = load_settings()
    llm = SiliconFlowClient(settings.llm, settings.embedding, settings.siliconflow_api_key)
    try:
        texts = sorted({t for pairs in GROUPS.values() for pair in pairs for t in pair})
        vectors = np.asarray(await llm.embed(texts), dtype=np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        vector_of = dict(zip(texts, vectors))
        print(f"嵌入模型：{settings.embedding.model}，{len(texts)} 句，{vectors.shape[1]} 维\n")
        for name, pairs in GROUPS.items():
            sims = [float(vector_of[a] @ vector_of[b]) for a, b in pairs]
            print(f"== {name} ==  最小 {min(sims):.2f}  平均 {np.mean(sims):.2f}  最大 {max(sims):.2f}")
            for (a, b), sim in sorted(zip(pairs, sims), key=lambda x: x[1]):
                print(f"   {sim:.2f}  {a}  |  {b}")
            print()
        lt = settings.memory.long_term
        print(f"当前配置：duplicate {lt.duplicate_threshold}  update {lt.update_threshold}  retrieval_min {lt.retrieval_min_score}")
    finally:
        await llm.close()


if __name__ == "__main__":
    asyncio.run(main())
