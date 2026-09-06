"""长期记忆：博士的偏好、重要的人、长期计划、历史事件。

把 storage（存）、retriever（找）、summarizer（模型判断）三个部件组合起来，对外这些动作：
  add()              写入一条记忆，自带去重
  search()           检索（向量 + 关键词两路融合，见 retrieval.py）
  forget()           删除
  learn_from_turn()  一轮对话结束后自动提取并写入（自动通道）
  compact()          归纳压缩：删过期的计划/事件，合并相似的记忆对（退出时或 /memory compact）
  save_session() / last_session()  会话摘要："上次聊到哪"

记忆有两条进入通道，最后汇到同一张表，靠去重互不打架：
  自动通道：learn_from_turn，博士完全不用管
  主动通道：阿米娅调 remember 工具（tools/builtins/memory.py），最终也是 add()

去重规则（写入时和库里最像的那条比余弦相似度，阈值用 scripts/calibrate_memory.py 标定）：
  >= duplicate_threshold  近乎原句重复：不写，只把旧的重要性取较大值、算作用过一次
  >= update_threshold     候选区间：相似度分不清"同义改写"和"同一话题不同事实"，交给模型判断，
                          同一件事就合并成一句替换旧的，不同的事就照常新增
  否则                    新记忆

profile() 是"人物画像"：重要性最高的几条稳定事实（偏好、人物、事实，不含有时效的计划和事件），
每轮固定注入上下文，不依赖相似度。这样"你记得我什么"这类泛问也有底子，她对博士始终有个基本印象。
"""

import asyncio
import logging

from amiya.config import LongTermMemorySettings
from amiya.memory.retrieval import MemoryRetriever
from amiya.memory.storage import MemoryRecord, MemoryStorage
from amiya.memory.summarizer import MemorySummarizer

logger = logging.getLogger(__name__)

SESSION_KIND = "session"      # 会话摘要也存在同一张表里，用这个类型区分；不进画像，但能被检索到（"上次我们聊了什么"）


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
        content = content.strip().rstrip("。.！!")       # 统一去掉句末标点，"花生过敏"和"花生过敏。"才是同一条
        async with self._write_lock:
            vector = await self.retriever.embed(content)
            matches = self.retriever.rank(vector, top_k=1, min_similarity=0.0)
            if matches:
                existing, similarity = matches[0]
                # 字面相同不必问模型（实测模型面对只差标点的两句会答"不同"）
                if similarity >= self.settings.duplicate_threshold or existing.content == content:
                    self.storage.update(existing.id, existing.content, max(existing.importance, importance), existing.embedding)
                    self.storage.touch([existing.id])
                    self.retriever.refresh()
                    logger.info("记忆已存在（相似度 %.2f）：%s", similarity, existing.content)
                    return f"已经记得这件事了（#{existing.id}：{existing.content}）"
                if similarity >= self.settings.update_threshold:
                    merged = await self.summarizer.reconcile(existing.content, content)
                    if merged is not None:
                        merged_vector = vector if merged == content else await self.retriever.embed(merged)
                        self.storage.update(existing.id, merged, max(existing.importance, importance), merged_vector)
                        self.retriever.refresh()
                        logger.info("记忆已合并（相似度 %.2f）：%s + %s -> %s", similarity, existing.content, content, merged)
                        return f"已更新记忆 #{existing.id}：{merged}"
                    logger.info("相似但是两件事（相似度 %.2f）：%s | %s", similarity, existing.content, content)
            memory_id = self.storage.insert(content, kind, importance, vector, source)
            self.retriever.refresh()
            logger.info("新记忆 #%d [%s %.1f]：%s", memory_id, kind, importance, content)
            return f"已记住 #{memory_id}：{content}"

    async def search(self, query: str, top_k: int | None = None) -> list[MemoryRecord]:
        return await self.retriever.search(query, top_k)

    def profile(self) -> list[MemoryRecord]:
        """人物画像：稳定事实里重要性最高的前 profile_top_k 条（同分时用得多的优先）。"""
        stable = [r for r in self.storage.all() if r.kind in ("preference", "person", "fact")]
        stable.sort(key=lambda r: (r.importance, r.use_count), reverse=True)
        return stable[:self.settings.profile_top_k]

    async def forget(self, memory_id: int) -> bool:
        async with self._write_lock:
            deleted = self.storage.delete(memory_id)
            self.retriever.refresh()
        return deleted

    async def learn_from_turn(self, user_text: str) -> int:
        """自动通道：从博士这一句话里提取值得记的内容并写入，返回写入了几条。"""
        if len(user_text.strip()) < self.settings.min_user_chars:
            return 0
        facts = await self.summarizer.extract(user_text)
        written = 0
        for fact in facts:
            if fact["importance"] < self.settings.min_importance:
                continue
            await self.add(fact["content"], fact["kind"], fact["importance"], source="auto")
            written += 1
        return written

    async def compact(self) -> str:
        """归纳压缩，两步，返回一句人话说明做了什么。

        1. 过期清理：计划和事件连同当前时间交给模型，它挑出已经过去、以后用不到的，直接删除
        2. 相似合并：库里两两相似度不低于 update_threshold 的记忆对，交给模型判断是否同一件事，是就合并成一条
           （和写入时的去重是同一个判断，只是写入时漏网的、或后来才变得相似的，在这里补上）
        每次最多处理 max_merge_pairs 对，退出时不会等太久。
        """
        async with self._write_lock:
            deleted = 0
            dated = [r for r in self.storage.all() if r.kind in ("plan", "event")]
            if dated:
                for memory_id in await self.summarizer.expired(dated, self.settings.expire_days):
                    if self.storage.delete(memory_id):
                        deleted += 1
                        logger.info("删除过期记忆 #%d", memory_id)
                self.retriever.refresh()

            merged = 0
            touched: set[int] = set()
            for old, new, similarity in self.retriever.similar_pairs(self.settings.update_threshold, self.settings.max_merge_pairs):
                if old.id in touched or new.id in touched or SESSION_KIND in (old.kind, new.kind):
                    continue                                  # 一条记忆一次只参与一次合并；会话摘要不合并
                merged_text = await self.summarizer.reconcile(old.content, new.content)
                if merged_text is None:
                    continue
                self.storage.update(old.id, merged_text, max(old.importance, new.importance), await self.retriever.embed(merged_text))
                self.storage.delete(new.id)
                touched.update({old.id, new.id})
                merged += 1
                logger.info("合并记忆（相似度 %.2f）：%s + %s -> %s", similarity, old.content, new.content, merged_text)
            self.retriever.refresh()
        return f"记忆整理完成：删除过期 {deleted} 条，合并 {merged} 对"

    async def save_session(self, summary: str) -> None:
        """存一条会话摘要，只保留最近 session_keep 条。"""
        async with self._write_lock:
            self.storage.insert(summary, SESSION_KIND, 0.3, await self.retriever.embed(summary), source="session")
            sessions = [r for r in self.storage.all() if r.kind == SESSION_KIND]
            for old in sessions[:-self.settings.session_keep]:
                self.storage.delete(old.id)
            self.retriever.refresh()

    def last_session(self) -> MemoryRecord | None:
        sessions = [r for r in self.storage.all() if r.kind == SESSION_KIND]
        return sessions[-1] if sessions else None
