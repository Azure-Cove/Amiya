"""一个最小的 MCP 服务器，只用于测试 Amiya 的 MCP 客户端。

用 stdio 方式运行：python tests/mcp_echo_server.py
提供三个工具：echo（普通）、add（标记为只读）、wipe（标记为破坏性，用来验证危险工具需要确认）。
"""

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

server = MCPServer("echo")


@server.tool(description="把文字原样返回")
def echo(text: str) -> str:
    return f"echo:{text}"


@server.tool(description="两个整数相加", annotations=ToolAnnotations(read_only_hint=True))
def add(a: int, b: int) -> int:
    return a + b


@server.tool(description="删除某个东西（演示用，什么都不会真删）", annotations=ToolAnnotations(destructive_hint=True))
def wipe(target: str) -> str:
    return f"已删除 {target}"


if __name__ == "__main__":
    server.run("stdio")
