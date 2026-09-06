"""Agent 主循环：处理"一次用户输入"。

handle_input 是一个异步生成器：模型每生成几个字，它就产出一次，调用方这样用：
    async for piece in runtime.handle_input("你好"):
        ...  # piece 是几个字
循环结束时这一轮已经记进记忆。这样做是为了让语音合成能在模型还在生成时就开始。

工具调用循环（把"聊天程序"变成"Agent"的那几行）：
  1. 把已注册工具的描述随消息一起发给模型
  2. 模型的回复有两种：文字片段（照常产出去），或者一组 tool_calls（"我要调这些工具"）
  3. 有 tool_calls 就执行，把结果作为 role=tool 的消息追加到本轮对话末尾，回到第 1 步再调一次
  4. 没有 tool_calls 就说明这是最终回复，结束
  5. 最多 max_rounds 轮；最后一轮不再提供工具，逼模型直接回答，保证一定会停
选工具的是模型自己，我们只负责告诉它有哪些、执行它要的、把结果还回去。
"""

import logging
from collections.abc import AsyncIterator

from amiya.agent.context import ContextBuilder
from amiya.agent.executor import Executor
from amiya.agent.planner import Planner
from amiya.agent.state import AgentState
from amiya.llm.base import LLMClient, Message
from amiya.memory.manager import MemoryManager
from amiya.utils.time import now

logger = logging.getLogger(__name__)


class AgentRuntime:

    def __init__(
        self,
        llm: LLMClient,
        memory: MemoryManager,
        context: ContextBuilder,
        state: AgentState,
        planner: Planner | None = None,      # 不给 planner 和 executor 就是纯聊天，不会调工具
        executor: Executor | None = None,
        max_rounds: int = 5,
    ):
        self.llm = llm
        self.memory = memory
        self.context = context
        self.state = state
        self.planner = planner
        self.executor = executor
        self.max_rounds = max_rounds

    async def handle_input(self, user_text: str) -> AsyncIterator[str]:
        """处理一次用户输入，一边产出阿米娅回复的文字片段。"""
        self.state.is_busy = True
        self.state.last_user_input_at = now()
        try:
            messages = await self.context.build(user_text)
            turn_start = len(messages) - 1      # 本轮从博士这条 user 消息开始，之后追加的都属于本轮
            tools = self.planner.select_tools(user_text) if self.planner and self.executor else []

            for round_no in range(self.max_rounds + 1):
                tools_this_round = tools if round_no < self.max_rounds else []
                text_parts: list[str] = []
                tool_calls = []
                async for kind, value in self.llm.chat_stream(messages, tools=tools_this_round or None):
                    if kind == "text":
                        text_parts.append(value)
                        yield value
                    else:
                        tool_calls = value

                if not tool_calls:
                    messages.append(Message(role="assistant", content="".join(text_parts)))
                    break       # 模型直接回答了，这就是最终回复

                # 模型要调工具：把它这条消息（含调用）记入本轮对话，执行，把结果追加，再来一轮
                self.state.current_task = "、".join(call.name for call in tool_calls)
                logger.info("第 %d 轮工具调用：%s", round_no + 1, self.state.current_task)
                messages.append(Message(role="assistant", content="".join(text_parts), tool_calls=tool_calls))
                messages.extend(await self.executor.run(tool_calls))

            # 整轮（user、若干 assistant、若干 tool）原样记进短期记忆，模型下次才知道事情是靠调工具做成的
            turn = messages[turn_start:]
            logger.info("本轮 %d 条消息，回复 %d 字", len(turn), sum(len(m.content) for m in turn if m.role == "assistant"))
            await self.memory.remember_turn(turn)
            self.state.turn_count += 1
        finally:
            self.state.is_busy = False
            self.state.current_task = None
