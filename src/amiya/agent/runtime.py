"""Agent 主循环：处理"一次用户输入"。

handle_input 是一个异步生成器：模型每生成几个字，它就产出一次，调用方这样用：
    async for piece in runtime.handle_input("你好"):
        ...  # piece 是几个字
循环结束时这一轮已经记进记忆。这样做是为了让语音合成能在模型还在生成时就开始。

目前是最简可用版本：
  组装上下文 -> 流式调用模型、边收边产出 -> 记录这一轮

TODO（工具调用循环）：
  先用 llm.chat()（整段、不流式）拿回复；若带 tool_calls：
    1. executor.run(tool_calls) 得到 tool 消息
    2. 把 assistant 消息和 tool 消息都追加到本轮 messages
    3. 再调一次，重复直到回复里没有 tool_calls
  最后一轮（没有工具调用的那次）改用 chat_stream 流式产出。循环次数要设上限。
"""

import logging
from collections.abc import AsyncIterator

from amiya.agent.context import ContextBuilder
from amiya.agent.state import AgentState
from amiya.llm.base import LLMClient
from amiya.memory.manager import MemoryManager
from amiya.utils.time import now

logger = logging.getLogger(__name__)


class AgentRuntime:

    def __init__(self, llm: LLMClient, memory: MemoryManager, context: ContextBuilder, state: AgentState):
        self.llm = llm
        self.memory = memory
        self.context = context
        self.state = state

    async def handle_input(self, user_text: str) -> AsyncIterator[str]:
        """处理一次用户输入，一边产出阿米娅回复的文字片段。"""
        self.state.is_busy = True
        self.state.last_user_input_at = now()
        try:
            messages = await self.context.build(user_text)
            pieces = []
            async for piece in self.llm.chat_stream(messages):
                pieces.append(piece)
                yield piece
            reply = "".join(pieces).strip()
            logger.info("模型回复 %d 字", len(reply))

            await self.memory.remember_turn(user_text, reply)
            self.state.turn_count += 1
        finally:
            self.state.is_busy = False
