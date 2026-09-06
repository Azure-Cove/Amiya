"""长期记忆：博士的偏好、重要的人、长期计划、历史事件。

把 storage（存）、retriever（找）、summarizer（提取）三个部件组合起来，对外四个动作：
  add()              写入一条记忆，自带去重
  search()           检索
  forget()           删除
  learn_from_turn()  一轮对话结束后自动提取并写入（自动通道）

记忆有两条进入通道，最后汇到同一张表，靠去重互不打架：
  自动通道：learn_from_turn，博士完全不用管
  主动通道：阿米娅调 remember 工具（tools/builtins/memory.py），最终也是 add()

去重规则（写入时和库里最像的那条比余弦相似度）：
  >= duplicate_threshold  视为同一条：不写，只把旧的重要性取较大值、算作用过一次
  >= update_threshold     视为同一件事的新说法：用新内容替换旧的
  否则                    新记忆
"""

import asyncio
import logging

from amiya.config import LongTermMemorySettings
from amiya.memory.retrieval import MemoryRetriever
from amiya.memory.storage import MemoryRecord, MemoryStorage
from amiya.memory.summarizer import MemorySummarizer

logger = logging.getLogger(__name__)


class LongTermMemory:

    def __init__(self, settings: LongTermMemorySettings, storage: MemoryStorage,
                 retriever: MemoryRetriever, summarizer: MemorySummarizer):
        self.settings = settings
        self.storage = storage
        self.retriever = retriever
        self.summarizer = summarizer
        self._write_lock = asyncio.Lock()     # 自动提取在后台跑，和主动 remember 可能同时写，一次只让一个写

    async def add(self, content: str, kind: str, importance: float, source: str) -> str:
        """写入一条记忆（自带去重），返回一句人话说明发生了什么。"""
        async with self._write_lock:
            vector = await self.retriever.embed(content)
            matches = self.retriever.rank(vector, top_k=1, min_similarity=0.0)
            if matches:
                existing, similarity = matches[0]
                if similarity >= self.settings.duplicate_threshold:
                    self.storage.update(existing.id, existing.content, max(existing.importance, importance), existing.embedding)
                    self.storage.touch([existing.id])
                    self.retriever.refresh()
                    logger.info("记忆已存在（相似度 %.2f）：%s", similarity, existing.content)
                    return f"已经记得这件事了（#{existing.id}：{existing.content}）"
                if similarity >= self.settings.update_threshold:
                    self.storage.update(existing.id, content, max(existing.importance, importance), vector)
                    self.retriever.refresh()
                    logger.info("记忆已更新（相似度 %.2f）：%s -> %s", similarity, existing.content, content)
                    return f"已更新记忆 #{existing.id}：{content}"
            memory_id = self.storage.insert(content, kind, importance, vector, source)
            self.retriever.refresh()
            logger.info("新记忆 #%d [%s %.1f]：%s", memory_id, kind, importance, content)
            return f"已记住 #{memory_id}：{content}"

    async def search(self, query: str, top_k: int | None = None) -> list[MemoryRecord]:
        return await self.retriever.search(query, top_k)

    async def forget(self, memory_id: int) -> bool:
        async with self._write_lock:
            deleted = self.storage.delete(memory_id)
            self.retriever.refresh()
        return deleted

    async def learn_from_turn(self, user_text: str, reply: str) -> int:
        """自动通道：从这一轮里提取值得记的内容并写入，返回写入了几条。"""
        if len(user_text.strip()) < self.settings.min_user_chars:
            return 0
        facts = await self.summarizer.extract(user_text, reply)
        written = 0
        for fact in facts:
            if fact["importance"] < self.settings.min_importance:
                continue
            await self.add(fact["content"], fact["kind"], fact["importance"], source="auto")
            written += 1
        return written
