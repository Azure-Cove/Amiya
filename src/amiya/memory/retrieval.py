"""记忆检索（骨架）：给一段查询文本，找出最相关的几条长期记忆。

设想的流程（线性）：
  1. 用 llm.embed([query]) 得到查询向量
  2. storage.all() 读出全部记忆和它们的向量
  3. numpy 算余弦相似度，按分数排序
  4. 返回前 top_k 条的 content

TODO: 结构化检索（按 kind、按时间）可以在第 2 步先过滤。
"""

from amiya.llm.base import LLMClient
from amiya.memory.storage import MemoryStorage


class MemoryRetriever:

    def __init__(self, llm: LLMClient, storage: MemoryStorage, top_k: int):
        self.llm = llm
        self.storage = storage
        self.top_k = top_k

    async def search(self, query: str) -> list[str]:
        """返回与 query 最相关的记忆内容，最多 top_k 条。"""
        raise NotImplementedError("TODO: embed -> 余弦相似度 -> top_k")
