"""Agent 测试：用假的 LLM 客户端验证流式产出、记忆写入，以及工具调用循环。全部不联网。"""

import asyncio

from amiya.agent.context import ContextBuilder
from amiya.agent.executor import Executor
from amiya.agent.planner import Planner
from amiya.agent.runtime import AgentRuntime
from amiya.agent.state import AgentState
from amiya.config import Prompts
from amiya.llm.base import ChatResponse, LLMClient, Message, ToolCall
from amiya.memory.manager import MemoryManager
from amiya.memory.short_term import ShortTermMemory
from amiya.tools.dispatcher import ToolDispatcher
from amiya.tools.permissions import PermissionGuard
from amiya.tools.registry import Tool, ToolRegistry

NO_PARAMS = {"type": "object", "properties": {}}


class FakeLLM(LLMClient):
    """看到有工具可用且还没拿到工具结果时就调一次 get_time，否则直接回答。"""

    def __init__(self, always_call_tools: bool = False):
        self.always_call_tools = always_call_tools
        self.calls = 0

    async def chat(self, messages, tools=None):
        return ChatResponse(message=Message(role="assistant", content="整段回复"), usage={})

    async def chat_stream(self, messages, tools=None):
        self.calls += 1
        has_result = any(m.role == "tool" for m in messages)
        if tools and (self.always_call_tools or not has_result):
            yield ("text", "我看一下。")
            yield ("tool_calls", [ToolCall(id=f"c{self.calls}", name="get_time", arguments={})])
            return
        last_result = next((m.content for m in reversed(messages) if m.role == "tool"), "")
        for piece in ["现在是", last_result or messages[-1].content]:
            yield ("text", piece)

    async def embed(self, texts):
        return [[0.0] for _ in texts]

    async def close(self):
        pass


def _build(llm, max_rounds=5, with_tools=True):
    prompts = Prompts(system="s", persona="p", memory="m", proactive="pr")
    memory = MemoryManager(short_term=ShortTermMemory(max_turns=5))
    planner = executor = None
    calls_made = []
    if with_tools:
        async def get_time() -> str:
            calls_made.append(1)
            return "12:00"
        registry = ToolRegistry()
        registry.register(Tool(name="get_time", description="时间", parameters=NO_PARAMS, handler=get_time))
        dispatcher = ToolDispatcher(registry, PermissionGuard(None, [], []), timeout_seconds=1, max_result_chars=100)
        planner, executor = Planner(registry, deny=[]), Executor(dispatcher)
    runtime = AgentRuntime(llm, memory, ContextBuilder(prompts, memory), AgentState(),
                           planner=planner, executor=executor, max_rounds=max_rounds)
    return runtime, memory, calls_made


def _collect(runtime, text):
    async def go():
        return [piece async for piece in runtime.handle_input(text)]
    return asyncio.run(go())


def test_plain_chat_without_tools_streams_and_records():
    runtime, memory, _ = _build(FakeLLM(), with_tools=False)
    assert _collect(runtime, "你好") == ["现在是", "你好"]
    assert runtime.state.turn_count == 1 and runtime.state.is_busy is False
    history = memory.short_term.recent()
    assert [m.role for m in history] == ["user", "assistant"]
    assert history[1].content == "现在是你好"


def test_tool_loop_executes_and_feeds_result_back():
    llm = FakeLLM()
    runtime, memory, calls_made = _build(llm)
    pieces = _collect(runtime, "几点了")

    assert pieces == ["我看一下。", "现在是", "12:00"]     # 第一轮说了一句并调工具，第二轮拿着结果回答
    assert llm.calls == 2 and len(calls_made) == 1
    history = memory.short_term.recent()
    # 整轮原样进短期记忆：user -> assistant(带调用) -> tool 结果 -> assistant 最终回复
    assert [m.role for m in history] == ["user", "assistant", "tool", "assistant"]
    assert history[1].tool_calls[0].name == "get_time" and history[2].content == "12:00"
    assert history[3].content == "现在是12:00"
    assert runtime.state.current_task is None


def test_tool_loop_is_bounded_by_max_rounds():
    llm = FakeLLM(always_call_tools=True)
    runtime, _, calls_made = _build(llm, max_rounds=3)
    pieces = _collect(runtime, "一直查")

    assert len(calls_made) == 3                # 只允许 3 轮工具调用
    assert llm.calls == 4                      # 第 4 次调用不给工具，模型只能直接回答
    assert pieces[-2:] == ["现在是", "12:00"]


class ScriptedMemory(MemoryManager):
    """记忆管理器的替身：按查询返回预设的资料，记录收到的查询。"""

    def __init__(self, passages_by_query: dict, last_session: str | None = None):
        super().__init__(short_term=ShortTermMemory(max_turns=5))
        self.passages_by_query = passages_by_query
        self.session = last_session
        self.queries = []

    async def recall(self, query):
        return []

    async def recall_documents(self, query):
        self.queries.append(query)
        return self.passages_by_query.get(query, [])

    def last_session(self):
        return self.session


def test_context_carries_topic_across_short_follow_ups_and_mentions_last_session():
    prompts = Prompts(system="s", persona="p", memory="m", proactive="pr")
    memory = ScriptedMemory({"手冲咖啡怎么做": ["【咖啡】水温 92 度"]}, last_session="（9月5日）上次聊了咖啡")
    builder = ContextBuilder(prompts, memory)
    run = asyncio.run

    first = run(builder.build("手冲咖啡怎么做"))
    assert "上次对话（9月5日）上次聊了咖啡" in first[0].content and "水温 92 度" in first[0].content
    memory.short_term.add_turn([Message(role="user", content="手冲咖啡怎么做"), Message(role="assistant", content="水温 92 度")])

    second = run(builder.build("然后呢"))                       # 短句：上一句拼进查询；没查到就沿用上一轮的资料
    assert memory.queries[-1] == "手冲咖啡怎么做 然后呢"
    assert "水温 92 度" in second[0].content and "上次对话" not in second[0].content

    third = run(builder.build("我们来聊聊完全不同的话题，比如天气"))   # 长句查不到：不再沿用
    assert "水温 92 度" not in third[0].content
