"""MCP 生命周期与工具同步（骨架）。

启动时：读配置 -> 对每个 enabled 的 server 建 MCPClient 并 connect -> list_tools ->
        通过 adapters 转成内部 Tool -> 注册进 ToolRegistry
退出时：逐个 close
"""

from amiya.mcp.client import MCPClient
from amiya.tools.registry import ToolRegistry


class MCPManager:

    def __init__(self, servers_config: dict, registry: ToolRegistry):
        self.servers_config = servers_config
        self.registry = registry
        self.clients: list[MCPClient] = []

    async def start(self) -> None:
        raise NotImplementedError("TODO: 连接所有启用的 server 并同步工具")

    async def stop(self) -> None:
        raise NotImplementedError
