"""长期记忆（骨架）：用户偏好、重要人物、长期计划、历史事件。

把 storage（存）、retrieval（查）、summarizer（提取）三个部件组合起来，
对外只提供两个动作：learn_from_turn（从一轮对话学习）和 search（检索）。
"""

from amiya.config import LongTermMemorySettings
from amiya.llm.base import LLMClient
from amiya.memory.retrieval import MemoryRetriever
from amiya.memory.storage import MemoryStorage
from amiya.memory.summarizer import MemorySummarizer


class LongTermMemory:

    def __init__(
        self,
        settings: LongTermMemorySettings,
        llm: LLMClient,
        storage: MemoryStorage,
        retriever: MemoryRetriever,
        summarizer: MemorySummarizer,
    ):
        self.settings = settings
        self.llm = llm
        self.storage = storage
        self.retriever = retriever
        self.summarizer = summarizer

    async def learn_from_turn(self, user_text: str, reply: str) -> None:
        """提取这一轮里值得记住的内容，过滤重要性、去重后写入。"""
        raise NotImplementedError("TODO: summarizer.extract -> 过滤 -> embed -> storage.insert")

    async def search(self, query: str) -> list[str]:
        raise NotImplementedError("TODO: retriever.search")
