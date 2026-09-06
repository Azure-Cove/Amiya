"""连接一个外部 MCP 服务器。一个 MCPClient 对应 configs/mcp_servers.json 里的一个条目。

生命周期：connect() 打开传输并握手 -> list_tools() -> 若干次 call_tool() -> close()。
官方 SDK 的传输和会话都是 async 上下文管理器（async with），而我们需要它们在整个运行期间一直开着，
所以用 AsyncExitStack 把它们"进入"后存起来，close() 时按相反顺序退出。
注意：connect() 和 close() 必须在同一个 asyncio 任务里调用（SDK 底层 anyio 的取消作用域要求），
main.py 里它们都在主任务，满足。
"""

import json
import logging
from contextlib import AsyncExitStack

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.types import Tool as MCPTool

logger = logging.getLogger(__name__)


class MCPClient:

    def __init__(self, name: str, config: dict):
        self.name = name
        self.config = config          # transport / command / args / env / cwd / url ...
        self.session: ClientSession | None = None
        self._stack = AsyncExitStack()

    async def connect(self) -> None:
        """按配置打开传输（stdio 子进程或 HTTP），建立会话并握手。"""
        transport = self.config.get("transport", "stdio")
        if transport == "stdio":
            params = StdioServerParameters(
                command=self.config["command"],
                args=self.config.get("args", []),
                env=self.config.get("env"),
                cwd=self.config.get("cwd"),
            )
            read, write = await self._stack.enter_async_context(stdio_client(params))
        elif transport in ("streamable-http", "http"):
            streams = await self._stack.enter_async_context(streamable_http_client(self.config["url"]))
            read, write = streams[0], streams[1]
        else:
            raise ValueError(f"不支持的 transport：{transport}（可选 stdio / streamable-http）")

        self.session = await self._stack.enter_async_context(ClientSession(read, write))
        init = await self.session.initialize()
        logger.info("MCP 服务器 %s 已连接：%s", self.name, getattr(init.server_info, "name", "?"))

    async def list_tools(self) -> list[MCPTool]:
        """返回服务器提供的工具描述（name / description / input_schema / annotations）。"""
        return (await self.session.list_tools()).tools

    async def call_tool(self, name: str, arguments: dict) -> str:
        """调用一个工具，把返回内容压成一段给模型看的文字。"""
        result = await self.session.call_tool(name, arguments)
        texts = [item.text for item in result.content if getattr(item, "text", None)]
        others = [item.type for item in result.content if not getattr(item, "text", None)]
        text = "\n".join(texts)
        if not text and result.structured_content:
            text = json.dumps(result.structured_content, ensure_ascii=False)
        if not text:
            text = "（工具没有返回文字）"
        if others:
            text += f"\n（另有 {len(others)} 项非文字内容：{', '.join(others)}，暂不支持）"
        if result.is_error:
            return f"错误：{text}"
        return text

    async def close(self) -> None:
        await self._stack.aclose()
        self.session = None
