"""本机状态和系统工具（骨架）：时间、电量、CPU/内存、打开程序等。"""

from amiya.tools.registry import Tool, ToolRegistry


async def get_current_time() -> str:
    raise NotImplementedError


def register(registry: ToolRegistry) -> None:
    registry.register(Tool(
        name="get_current_time",
        description="获取当前日期和时间",
        parameters={"type": "object", "properties": {}},
        handler=get_current_time,
    ))
    # TODO: 更多系统工具
