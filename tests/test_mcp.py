"""MCP 的测试：适配器用假客户端做单元测试；管理器对着 tests/mcp_echo_server.py 做真实的 stdio 集成测试。"""

import asyncio
import sys
from pathlib import Path

from mcp.types import Tool as MCPTool
from mcp.types import ToolAnnotations

from amiya.llm.base import ToolCall
from amiya.mcp.adapters import to_internal_tool
from amiya.mcp.manager import MCPManager
from amiya.tools.dispatcher import ToolDispatcher
from amiya.tools.permissions import PermissionGuard
from amiya.tools.registry import ToolRegistry

ROOT = Path(__file__).resolve().parents[1]


class FakeClient:
    name = "fake"

    def __init__(self):
        self.calls = []

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        return f"{name} 收到 {arguments}"


def _mcp_tool(name, annotations=None):
    return MCPTool(name=name, description=f"{name} 的说明",
                   input_schema={"type": "object", "properties": {"x": {"type": "string"}}}, annotations=annotations)


def test_adapter_maps_name_schema_and_handler():
    client = FakeClient()
    tool = to_internal_tool(client, _mcp_tool("read"))
    assert tool.name == "fake__read"                                  # 加服务器前缀
    assert tool.description == "[fake] read 的说明"
    assert tool.parameters["properties"]["x"]["type"] == "string"    # inputSchema 原样就是 JSON Schema
    assert asyncio.run(tool.handler(x="1")) == "read 收到 {'x': '1'}"
    assert client.calls == [("read", {"x": "1"})]                    # 调用时用的是服务器里的原名


def test_adapter_decides_dangerous_from_hints_and_policy():
    client = FakeClient()
    read_only = _mcp_tool("a", ToolAnnotations(read_only_hint=True))
    explicitly_safe = _mcp_tool("b", ToolAnnotations(destructive_hint=False))
    destructive = _mcp_tool("c", ToolAnnotations(destructive_hint=True))
    unknown = _mcp_tool("d")

    assert not to_internal_tool(client, read_only).dangerous
    assert not to_internal_tool(client, explicitly_safe).dangerous
    assert to_internal_tool(client, destructive).dangerous
    assert to_internal_tool(client, unknown).dangerous               # 没说就当它会改东西
    assert to_internal_tool(client, read_only, confirm="all").dangerous
    assert not to_internal_tool(client, destructive, confirm="none").dangerous


def test_manager_connects_echo_server_over_stdio_and_tools_work():
    config = {
        "echo": {"enabled": True, "transport": "stdio", "command": sys.executable,
                 "args": [str(ROOT / "tests" / "mcp_echo_server.py")]},
        "off": {"enabled": False},
        "broken": {"enabled": True, "transport": "stdio", "command": sys.executable, "args": ["-c", "import sys; sys.exit(3)"],
                   "connect_timeout_seconds": 10},
    }
    registry = ToolRegistry()
    manager = MCPManager(config, registry)
    dispatcher = ToolDispatcher(registry, PermissionGuard(None, [], []), timeout_seconds=20, max_result_chars=500)

    async def go():
        await manager.start()
        try:
            assert sorted(registry.names()) == ["echo__add", "echo__echo", "echo__wipe"]
            assert not registry.get("echo__add").dangerous and registry.get("echo__wipe").dangerous
            assert "broken" in manager.errors and "broken" not in manager.clients     # 坏服务器不影响其它
            assert any("echo：已连接，3 个工具" in line for line in manager.status())

            ok = await dispatcher.dispatch(ToolCall(id="1", name="echo__add", arguments={"a": 1, "b": 2}))
            bad = await dispatcher.dispatch(ToolCall(id="2", name="echo__add", arguments={"a": "x"}))
            denied = await dispatcher.dispatch(ToolCall(id="3", name="echo__wipe", arguments={"target": "全部"}))
            return ok, bad, denied
        finally:
            await manager.stop()

    ok, bad, denied = asyncio.run(go())
    assert ok == "3"
    assert bad.startswith("错误：")                                   # 服务器报的错以文字返回给模型
    assert denied.startswith("未执行：") and "高风险" in denied          # 破坏性工具没有确认渠道时被拒绝
