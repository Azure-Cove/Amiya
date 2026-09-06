import pytest

from amiya.tools.registry import Tool, ToolRegistry


async def _noop(**kwargs) -> str:
    return "ok"


def test_registry_rejects_duplicate_names():
    registry = ToolRegistry()
    tool = Tool(name="t", description="d", parameters={"type": "object", "properties": {}}, handler=_noop)
    registry.register(tool)
    with pytest.raises(ValueError):
        registry.register(tool)
    assert registry.openai_schemas()[0]["function"]["name"] == "t"


# TODO: dispatcher / permissions 实现后补充
