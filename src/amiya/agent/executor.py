"""工具执行和结果回传（骨架）。

设想的职责：模型回复里带了 tool_calls 时，逐个执行，把结果包装成 role=tool 的消息。
真正的执行逻辑（权限确认、调用、记录）在 tools/dispatcher.py，这里只是 Agent 侧的薄封装。

TODO: 在 runtime.handle_input 的工具循环里接入。
"""

from amiya.llm.base import Message, ToolCall
from amiya.tools.dispatcher import ToolDispatcher


class Executor:

    def __init__(self, dispatcher: ToolDispatcher):
        self.dispatcher = dispatcher

    async def run(self, tool_calls: list[ToolCall]) -> list[Message]:
        """按顺序执行每个工具调用，返回对应的 tool 消息列表（顺序与输入一致）。"""
        results = []
        for call in tool_calls:
            output = await self.dispatcher.dispatch(call)
            results.append(Message(role="tool", content=output, tool_call_id=call.id))
        return results
