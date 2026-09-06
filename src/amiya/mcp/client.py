"""连接一个外部 MCP Server（骨架）。

一个 MCPClient 对应一个 server。生命周期：
  await connect()      按 configs/mcp_servers.json 里的配置启动子进程（stdio）或连接 HTTP
  await list_tools()   拿到这个 server 提供的工具列表
  await call_tool()    调用其中一个
  await close()

TODO: 用官方 SDK 实现
  from mcp import ClientSession, StdioServerParameters
  from mcp.client.stdio import stdio_client
"""


class MCPClient:

    def __init__(self, name: str, config: dict):
        self.name = name
        self.config = config      # transport / command / args / url ...

    async def connect(self) -> None:
        raise NotImplementedError

    async def list_tools(self) -> list[dict]:
        """返回 [{name, description, inputSchema}, ...]。"""
        raise NotImplementedError

    async def call_tool(self, name: str, arguments: dict) -> str:
        raise NotImplementedError

    async def close(self) -> None:
        raise NotImplementedError
