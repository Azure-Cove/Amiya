"""统一记忆管理：Agent 只和这个类打交道。

  recall(query)                  -> 本轮要注入上下文的记忆文本
  remember_turn(user, reply)     -> 一轮对话结束后调用：更新短期记忆，必要时写入长期记忆

短期记忆已经可用；长期记忆目前为骨架，long_term 为 None 时跳过。
"""

import logging

from amiya.llm.base import Message
from amiya.memory.long_term import LongTermMemory
from amiya.memory.short_term import ShortTermMemory

logger = logging.getLogger(__name__)


class MemoryManager:

    def __init__(self, short_term: ShortTermMemory, long_term: LongTermMemory | None = None):
        self.short_term = short_term
        self.long_term = long_term

    async def recall(self, query: str) -> list[str]:
        """返回与 query 相关的长期记忆内容。长期记忆未启用时返回空列表。"""
        if self.long_term is None:
            return []
        return await self.long_term.search(query)

    async def remember_turn(self, user_text: str, reply: str) -> None:
        """记录一轮对话。"""
        self.short_term.add(Message(role="user", content=user_text))
        self.short_term.add(Message(role="assistant", content=reply))
        if self.long_term is not None:
            await self.long_term.learn_from_turn(user_text, reply)
