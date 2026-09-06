"""工具系统的测试：注册中心、权限判定、分发器。全部用假工具，不联网。"""

import asyncio

import pytest

from amiya.llm.base import ToolCall
from amiya.tools.dispatcher import ToolDispatcher
from amiya.tools.permissions import PermissionGuard
from amiya.tools.registry import Tool, ToolRegistry
from amiya.utils.security import SandboxViolation

NO_PARAMS = {"type": "object", "properties": {}}


async def _noop(**kwargs) -> str:
    return "ok"


# ---------- 注册中心 ----------

def test_registry_rejects_duplicate_names():
    registry = ToolRegistry()
    tool = Tool(name="t", description="d", parameters=NO_PARAMS, handler=_noop)
    registry.register(tool)
    with pytest.raises(ValueError):
        registry.register(tool)
    assert registry.openai_schemas()[0]["function"]["name"] == "t"


# ---------- 权限判定 ----------

def _decide(tool, asker=None, auto_allow=(), deny=()):
    guard = PermissionGuard(asker=asker, auto_allow=list(auto_allow), deny=list(deny))
    return asyncio.run(guard.check(tool, {"path": "x"}))


def test_permissions_three_tiers():
    safe = Tool(name="safe", description="", parameters=NO_PARAMS, handler=_noop)
    risky = Tool(name="risky", description="", parameters=NO_PARAMS, handler=_noop, dangerous=True)

    async def say_yes(question): return True
    async def say_no(question): return False

    assert _decide(safe).allowed                                   # 普通工具直接放行
    assert not _decide(safe, deny=["safe"]).allowed                # 配置禁用优先于一切
    assert not _decide(risky).allowed                              # 危险且无法确认 -> 拒绝
    assert _decide(risky, auto_allow=["risky"]).allowed            # 配置免确认
    assert _decide(risky, asker=say_yes).allowed                   # 博士同意
    assert not _decide(risky, asker=say_no).allowed                # 博士拒绝


# ---------- 分发器 ----------

def _make_dispatcher():
    async def echo(text: str) -> str:
        return f"echo:{text}"

    async def slow() -> str:
        await asyncio.sleep(5)
        return "too late"

    async def big() -> str:
        return "x" * 10_000

    async def boom() -> str:
        raise RuntimeError("炸了")

    async def escape() -> str:
        raise SandboxViolation("路径 ../.env 不在工作目录之内")

    registry = ToolRegistry()
    for name, handler, params in [
        ("echo", echo, {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}),
        ("slow", slow, NO_PARAMS), ("big", big, NO_PARAMS), ("boom", boom, NO_PARAMS), ("escape", escape, NO_PARAMS),
    ]:
        registry.register(Tool(name=name, description="", parameters=params, handler=handler))
    guard = PermissionGuard(asker=None, auto_allow=[], deny=[])
    return ToolDispatcher(registry, guard, timeout_seconds=0.2, max_result_chars=100)


def _run(dispatcher, name, arguments=None):
    return asyncio.run(dispatcher.dispatch(ToolCall(id="1", name=name, arguments=arguments or {})))


def test_dispatcher_never_raises_and_reports_in_text():
    d = _make_dispatcher()
    assert _run(d, "echo", {"text": "hi"}) == "echo:hi"
    assert "没有名为 nope 的工具" in _run(d, "nope")
    assert "参数不对" in _run(d, "echo", {"wrong_name": "hi"})      # 模型给错参数名
    assert "超过 0.2 秒" in _run(d, "slow")                          # 攻击 4：工具卡死
    assert "拒绝：路径 ../.env" in _run(d, "escape")                 # 攻击 1：逃出工作目录
    assert "RuntimeError: 炸了" in _run(d, "boom")

    truncated = _run(d, "big")                                       # 攻击 5：结果过大
    assert truncated.startswith("x" * 100) and "已截断" in truncated and "10000" in truncated
