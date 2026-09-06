"""MCP 生命周期与工具同步。

启动时：对 configs/mcp_servers.json 里每个 enabled 的服务器 -> 连接 -> 列工具 -> 转成内部 Tool 注册进 ToolRegistry。
某个服务器连不上只记一条警告，不影响 Amiya 启动，/mcp 命令能看到原因。
退出时：逐个关闭。
"""

import asyncio
import logging

from amiya.mcp.adapters import to_internal_tool
from amiya.mcp.client import MCPClient
from amiya.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


class MCPManager:

    def __init__(self, servers_config: dict, registry: ToolRegistry):
        self.servers_config = servers_config
        self.registry = registry
        self.clients: dict[str, MCPClient] = {}
        self.tool_names: dict[str, list[str]] = {}
        self.errors: dict[str, str] = {}

    async def start(self) -> None:
        for name, config in self.servers_config.items():
            if not config.get("enabled", False):
                continue
            client = MCPClient(name, config)
            try:
                # 用 asyncio.timeout 而不是 wait_for：Python 3.11 的 wait_for 会把 connect() 放进另一个任务，
                # 而 close() 在主任务，SDK 底层（anyio 取消作用域）要求进入和退出在同一个任务，否则退出时报错
                async with asyncio.timeout(config.get("connect_timeout_seconds", 30)):
                    await client.connect()
                registered = []
                for mcp_tool in await client.list_tools():
                    tool = to_internal_tool(client, mcp_tool, config.get("confirm", "hints"))
                    self.registry.register(tool)
                    registered.append(tool.name)
                self.clients[name] = client
                self.tool_names[name] = registered
                logger.info("MCP 服务器 %s 提供 %d 个工具：%s", name, len(registered), ", ".join(registered))
            except Exception as e:
                self.errors[name] = f"{type(e).__name__}: {e}"
                logger.warning("MCP 服务器 %s 连接失败，跳过：%s", name, self.errors[name])
                try:
                    await client.close()
                except Exception:
                    pass

    async def stop(self) -> None:
        for name, client in self.clients.items():
            try:
                await client.close()
            except Exception as e:
                logger.warning("关闭 MCP 服务器 %s 时出错：%s", name, e)
        self.clients.clear()

    def status(self) -> list[str]:
        """给 /mcp 命令看的一行一个服务器。"""
        lines = []
        for name, config in self.servers_config.items():
            if not config.get("enabled", False):
                lines.append(f"  {name}：未启用")
            elif name in self.clients:
                lines.append(f"  {name}：已连接，{len(self.tool_names[name])} 个工具：{', '.join(self.tool_names[name])}")
            else:
                lines.append(f"  {name}：连接失败（{self.errors.get(name, '未知原因')}）")
        return lines or ["  （configs/mcp_servers.json 里没有配置任何服务器）"]
