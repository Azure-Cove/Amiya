"""Agent 测试：用一个假的 LLM 客户端验证 handle_input 的流式产出和记忆写入，不联网。"""

import asyncio

from amiya.agent.context import ContextBuilder
from amiya.agent.runtime import AgentRuntime
from amiya.agent.state import AgentState
from amiya.config import Prompts
from amiya.llm.base import ChatResponse, LLMClient, Message
from amiya.memory.manager import MemoryManager
from amiya.memory.short_term import ShortTermMemory


class FakeLLM(LLMClient):
    async def chat(self, messages, tools=None):
        return ChatResponse(message=Message(role="assistant", content=f"收到：{messages[-1].content}"), usage={})

    async def chat_stream(self, messages):
        for piece in ["收到", "：", messages[-1].content]:
            yield piece

    async def embed(self, texts):
        return [[0.0] for _ in texts]

    async def close(self):
        pass


def test_handle_input_streams_and_records_turn():
    prompts = Prompts(system="s", persona="p", memory="m", proactive="pr")
    memory = MemoryManager(short_term=ShortTermMemory(max_turns=5))
    runtime = AgentRuntime(FakeLLM(), memory, ContextBuilder(prompts, memory), AgentState())

    async def collect():
        return [piece async for piece in runtime.handle_input("你好")]

    pieces = asyncio.run(collect())

    assert pieces == ["收到", "：", "你好"]
    assert runtime.state.turn_count == 1
    assert runtime.state.is_busy is False
    history = memory.short_term.recent()
    assert [m.role for m in history] == ["user", "assistant"]
    assert history[1].content == "收到：你好"
