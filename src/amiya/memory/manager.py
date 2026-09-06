"""统一记忆管理：Agent 只和这个类打交道。

  recall(query)          -> 本轮要注入上下文的长期记忆文本
  remember_turn(turn)    -> 一轮对话结束后调用：整轮消息存进短期记忆，必要时提取写入长期记忆

turn 是这一轮的全部消息：博士的一条 user、模型的若干 assistant（可能带 tool_calls）、若干 tool 结果。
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

    async def remember_turn(self, turn: list[Message]) -> None:
        """记录一轮对话。"""
        self.short_term.add_turn(turn)
        if self.long_term is not None:
            user_text = next((m.content for m in turn if m.role == "user"), "")
            reply = "".join(m.content for m in turn if m.role == "assistant")
            await self.long_term.learn_from_turn(user_text, reply)
