"""MCP 工具 -> 内部 Tool 的转换（骨架）。

MCP 的工具描述与 OpenAI 函数格式非常接近（name / description / inputSchema），
主要工作是：把 inputSchema 放到 Tool.parameters，把 handler 绑定为 client.call_tool。
工具名加上 server 名前缀（如 filesystem__read_file）避免不同 server 重名。
"""

from amiya.mcp.client import MCPClient
from amiya.tools.registry import Tool


def to_internal_tool(client: MCPClient, mcp_tool: dict) -> Tool:
    raise NotImplementedError
