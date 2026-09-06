"""记忆工具：让阿米娅在对话中主动记事、查事、忘事（主动通道）。

remember 和 recall 是普通工具；forget 会永久删除一条记忆，标记为 dangerous，执行前向博士确认。
要忘记某件事时的用法：先 recall 找到编号，再 forget 那个编号。
"""

from amiya.memory.long_term import LongTermMemory
from amiya.memory.summarizer import KINDS
from amiya.tools.registry import Tool, ToolRegistry


class MemoryTools:

    def __init__(self, long_term: LongTermMemory):
        self.long_term = long_term

    async def remember(self, content: str, kind: str = "fact", importance: float = 0.7) -> str:
        kind = kind if kind in KINDS else "fact"
        importance = min(max(float(importance), 0.0), 1.0)
        return await self.long_term.add(content.strip(), kind, importance, source="tool")

    async def recall(self, query: str) -> str:
        records = await self.long_term.search(query)
        if not records:
            return "没有找到相关的记忆"
        return "\n".join(f"#{r.id} [{r.kind}] {r.content}" for r in records)

    async def forget(self, memory_id: int) -> str:
        if await self.long_term.forget(int(memory_id)):
            return f"已忘记记忆 #{memory_id}"
        return f"没有编号为 {memory_id} 的记忆"


def register(registry: ToolRegistry, long_term: LongTermMemory) -> None:
    tools = MemoryTools(long_term)
    registry.register(Tool(
        name="remember",
        description="把关于博士的一件事长期记住，例如偏好、习惯、重要的人、计划。content 写成一句完整的话，"
                    "时间要换算成具体日期（如 9月9日），不要写'下周三'这类相对说法",
        parameters={
            "type": "object",
            "properties": {
                "content": {"type": "string", "description": "一句话，主语明确，时间用具体日期，例如：博士9月9日要交项目报告"},
                "kind": {"type": "string", "enum": sorted(KINDS), "description": "类型"},
                "importance": {"type": "number", "description": "重要性 0 到 1，默认 0.7"},
            },
            "required": ["content"],
        },
        handler=tools.remember,
    ))
    registry.register(Tool(
        name="recall",
        description="在长期记忆里查找与某件事相关的记忆，返回带编号的列表",
        parameters={"type": "object", "properties": {"query": {"type": "string", "description": "要查的内容"}}, "required": ["query"]},
        handler=tools.recall,
    ))
    registry.register(Tool(
        name="forget",
        description="删除一条长期记忆。先用 recall 找到编号，再传入编号",
        parameters={"type": "object", "properties": {"memory_id": {"type": "integer", "description": "记忆编号"}}, "required": ["memory_id"]},
        handler=tools.forget,
        dangerous=True,
    ))
