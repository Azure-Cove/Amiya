from amiya.llm.base import Message, ToolCall
from amiya.memory.short_term import ShortTermMemory


def _turn(i: int) -> list[Message]:
    return [Message(role="user", content=f"问{i}"), Message(role="assistant", content=f"答{i}")]


def test_short_term_keeps_only_recent_turns():
    memory = ShortTermMemory(max_turns=2)
    for i in range(4):
        memory.add_turn(_turn(i))
    assert [m.content for m in memory.recent()] == ["问2", "答2", "问3", "答3"]


def test_short_term_keeps_tool_trace_and_truncates_results():
    memory = ShortTermMemory(max_turns=5, max_tool_result_chars=10)
    memory.add_turn([
        Message(role="user", content="几点"),
        Message(role="assistant", content="我看看", tool_calls=[ToolCall(id="c1", name="get_time", arguments={})]),
        Message(role="tool", content="x" * 100, tool_call_id="c1"),
        Message(role="assistant", content="12 点"),
    ])
    history = memory.recent()
    assert [m.role for m in history] == ["user", "assistant", "tool", "assistant"]   # 整轮原样保留
    assert history[1].tool_calls[0].name == "get_time"
    assert history[2].content.startswith("x" * 10) and "已截断" in history[2].content
    assert history[2].tool_call_id == "c1"


# TODO: 长期记忆实现后补充 storage / retrieval / summarizer 的测试
