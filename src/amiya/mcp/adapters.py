"""MCP 工具 -> 内部 Tool 的转换。

两者的描述格式几乎一样：name / description / inputSchema（JSON Schema）。要做的只有三件事：
  1. 名字加上服务器前缀（filesystem__read_file），不同服务器的同名工具才不会撞车
  2. 执行函数绑定为 client.call_tool
  3. 决定要不要确认（dangerous），由配置里该服务器的 confirm 策略决定：
       hints  按服务器给的提示：read_only_hint 为真 -> 安全；destructive_hint 明确为假 -> 安全；
              其余都视为危险。MCP 规范里 destructive_hint 缺省为真，"没说就当它会改东西"
       all    这个服务器的所有工具都要确认
       none   全部免确认，只给完全信任的服务器
"""

from mcp.types import Tool as MCPTool

from amiya.mcp.client import MCPClient
from amiya.tools.registry import Tool


def to_internal_tool(client: MCPClient, mcp_tool: MCPTool, confirm: str = "hints") -> Tool:
    hints = mcp_tool.annotations
    if confirm == "all":
        dangerous = True
    elif confirm == "none":
        dangerous = False
    elif hints is not None and hints.read_only_hint:
        dangerous = False
    elif hints is not None and hints.destructive_hint is False:
        dangerous = False
    else:
        dangerous = True

    async def handler(**arguments) -> str:
        return await client.call_tool(mcp_tool.name, arguments)

    return Tool(
        name=f"{client.name}__{mcp_tool.name}",
        description=f"[{client.name}] {mcp_tool.description or mcp_tool.name}",
        parameters=mcp_tool.input_schema or {"type": "object", "properties": {}},
        handler=handler,
        dangerous=dangerous,
    )
