"""对话归纳与记忆压缩（骨架）。

两个职责：
  1. extract(user_text, reply)：从一轮对话里抽出值得长期记住的信息
     用 configs/prompts/memory.md 做提示词，让模型输出 JSON 列表
  2. compress()：定期把大量零碎记忆归纳成更少的几条，避免记忆库无限膨胀
"""

from amiya.llm.base import LLMClient


class MemorySummarizer:

    def __init__(self, llm: LLMClient, prompt: str):
        self.llm = llm
        self.prompt = prompt

    async def extract(self, user_text: str, reply: str) -> list[dict]:
        """返回 [{"content": ..., "kind": ..., "importance": ...}, ...]，没有则返回 []。"""
        raise NotImplementedError("TODO: 调模型 + 解析 JSON")

    async def compress(self) -> None:
        """把相似或过时的记忆合并。"""
        raise NotImplementedError
