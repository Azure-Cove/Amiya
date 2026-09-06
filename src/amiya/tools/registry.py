"""工具注册中心：所有可供模型调用的工具都登记在这里。

一个工具 = 名字 + 给模型看的描述 + 参数 JSON Schema + 真正执行的 Python 函数 + 是否高风险。
无论是内置工具还是 MCP 转换来的工具，最后都变成 Tool 对象放进 ToolRegistry。
"""

from dataclasses import dataclass
from typing import Any, Awaitable, Callable


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict                                  # JSON Schema，描述参数
    handler: Callable[..., Awaitable[str]]            # async def handler(**kwargs) -> str
    dangerous: bool = False                           # True 则执行前必须让用户确认


class ToolRegistry:

    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"工具重名：{tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        return self._tools[name]

    def names(self) -> list[str]:
        return list(self._tools)

    def openai_schemas(self) -> list[dict]:
        """转成传给模型的 tools 参数格式。"""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in self._tools.values()
        ]
