from amiya.llm.base import Message
from amiya.memory.short_term import ShortTermMemory


def test_short_term_keeps_only_recent_turns():
    memory = ShortTermMemory(max_turns=2)
    for i in range(6):
        memory.add(Message(role="user" if i % 2 == 0 else "assistant", content=str(i)))
    assert [m.content for m in memory.recent()] == ["2", "3", "4", "5"]


# TODO: 长期记忆实现后补充 storage / retrieval / summarizer 的测试
