"""统一记忆管理：Agent 只和这个类打交道。

  recall(query)            -> 本轮要注入上下文的长期记忆文本
  recall_documents(query)  -> 本轮要注入上下文的文档资料片段
  remember_turn(turn)      -> 一轮对话结束后调用：整轮消息存进短期记忆；长期记忆的提取放到后台任务里跑，
                              不让博士等这一次额外的模型调用。这是项目里第二处并发。
  wait_background()        -> 等所有后台提取结束（退出前和测试里用）
  last_session()           -> 上次会话的摘要文本，本次会话第一句时注入，让她知道"上次聊到哪"
  end_session(turn_count)  -> 退出时调用：写本次会话的摘要；本次轮数够多就顺便做一次归纳压缩

turn 是这一轮的全部消息：博士的一条 user、模型的若干 assistant（可能带 tool_calls）、若干 tool 结果。
long_term / documents 为 None 时对应的能力关闭。
"""

import asyncio
import logging

from amiya.llm.base import Message
from amiya.memory.documents import DocumentStore
from amiya.memory.long_term import LongTermMemory
from amiya.memory.short_term import ShortTermMemory
from amiya.utils.time import format_date_short

logger = logging.getLogger(__name__)


class MemoryManager:

    def __init__(self, short_term: ShortTermMemory, long_term: LongTermMemory | None = None,
                 documents: DocumentStore | None = None):
        self.short_term = short_term
        self.long_term = long_term
        self.documents = documents
        self._background: set[asyncio.Task] = set()

    async def recall_documents(self, query: str) -> list[str]:
        """返回与 query 相关的文档片段，每段标明来源文件，总字数不超过 max_context_chars。资料库未启用时返回空列表。"""
        if self.documents is None:
            return []
        passages: list[str] = []
        used = 0
        for chunk in await self.documents.search(query):
            passage = f"【{chunk.source}】{chunk.content}"
            if used + len(passage) > self.documents.settings.max_context_chars and passages:
                break
            passages.append(passage)
            used += len(passage)
        return passages

    async def recall(self, query: str) -> list[str]:
        """返回本轮要注入上下文的记忆：人物画像在前，与 query 相关的检索结果在后，每条带上记录日期。

        带日期是为了让模型能判断"下周三交报告"是否已经过期、两条矛盾的记忆哪条更新。
        """
        if self.long_term is None:
            return []
        records = self.long_term.profile()
        seen = {record.id for record in records}
        records += [record for record in await self.long_term.search(query) if record.id not in seen]
        return [f"（{format_date_short(record.created_at)}）{record.content}" for record in records]

    async def remember_turn(self, turn: list[Message]) -> None:
        """记录一轮对话。"""
        self.short_term.add_turn(turn)
        if self.long_term is None:
            return
        user_text = next((m.content for m in turn if m.role == "user"), "")
        # 后台提取：create_task 让它立刻开始跑但不等它；把任务存起来是为了它不被垃圾回收，也方便退出前等它。
        # 只交博士说的话，不交阿米娅的回复，原因见 summarizer.py 文件头
        task = asyncio.create_task(self._learn(user_text))
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    async def _learn(self, user_text: str) -> None:
        try:
            written = await self.long_term.learn_from_turn(user_text)
            if written:
                logger.info("这一轮自动记住了 %d 条", written)
        except Exception:
            logger.exception("后台记忆提取失败")

    async def wait_background(self) -> None:
        if self._background:
            await asyncio.gather(*self._background, return_exceptions=True)

    def last_session(self) -> str | None:
        """上次会话的摘要，带日期；没有则 None。"""
        if self.long_term is None:
            return None
        record = self.long_term.last_session()
        return f"（{format_date_short(record.created_at)}）{record.content}" if record else None

    async def end_session(self, turn_count: int) -> list[str]:
        """退出时：等后台提取写完，写一条会话摘要；本次对话轮数达到 summarize_every_turns 就做一次归纳压缩。返回几句说明。"""
        if self.long_term is None or turn_count == 0:
            return []
        await self.wait_background()
        notes = []
        summary = await self.long_term.summarizer.summarize_session(self.short_term.recent())
        if summary:
            await self.long_term.save_session(summary)
            notes.append(f"会话摘要：{summary}")
        if turn_count >= self.long_term.settings.summarize_every_turns:
            notes.append(await self.long_term.compact())
        return notes
