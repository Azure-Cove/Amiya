"""统一记忆管理：Agent 只和这个类打交道。

  recall(query)          -> 本轮要注入上下文的长期记忆文本
  remember_turn(turn)    -> 一轮对话结束后调用：整轮消息存进短期记忆；长期记忆的提取放到后台任务里跑，
                            不让博士等这一次额外的模型调用。这是项目里第三处并发。
  wait_background()      -> 等所有后台提取结束（退出前和测试里用）

turn 是这一轮的全部消息：博士的一条 user、模型的若干 assistant（可能带 tool_calls）、若干 tool 结果。
long_term 为 None 时只有短期记忆。
"""

import asyncio
import logging

from amiya.llm.base import Message
from amiya.memory.long_term import LongTermMemory
from amiya.memory.short_term import ShortTermMemory

logger = logging.getLogger(__name__)


class MemoryManager:

    def __init__(self, short_term: ShortTermMemory, long_term: LongTermMemory | None = None):
        self.short_term = short_term
        self.long_term = long_term
        self._background: set[asyncio.Task] = set()

    async def recall(self, query: str) -> list[str]:
        """返回与 query 相关的长期记忆内容。长期记忆未启用时返回空列表。"""
        if self.long_term is None:
            return []
        return [record.content for record in await self.long_term.search(query)]

    async def remember_turn(self, turn: list[Message]) -> None:
        """记录一轮对话。"""
        self.short_term.add_turn(turn)
        if self.long_term is None:
            return
        user_text = next((m.content for m in turn if m.role == "user"), "")
        reply = "".join(m.content for m in turn if m.role == "assistant")
        # 后台提取：create_task 让它立刻开始跑但不等它；把任务存起来是为了它不被垃圾回收，也方便退出前等它
        task = asyncio.create_task(self._learn(user_text, reply))
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    async def _learn(self, user_text: str, reply: str) -> None:
        try:
            written = await self.long_term.learn_from_turn(user_text, reply)
            if written:
                logger.info("这一轮自动记住了 %d 条", written)
        except Exception:
            logger.exception("后台记忆提取失败")

    async def wait_background(self) -> None:
        if self._background:
            await asyncio.gather(*self._background, return_exceptions=True)
