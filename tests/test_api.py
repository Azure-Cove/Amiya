"""API 的测试：令牌、HTTP 接口、WebSocket 事件流、远端确认危险操作、语音输入输出。全部用假模型、假语音，不联网。

没装 fastapi 时整个文件跳过（pip install fastapi "uvicorn[standard]"）。
"""

import asyncio
from pathlib import Path

import numpy as np
import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from amiya.agent.context import ContextBuilder  # noqa: E402
from amiya.agent.executor import Executor  # noqa: E402
from amiya.agent.planner import Planner  # noqa: E402
from amiya.agent.runtime import AgentRuntime  # noqa: E402
from amiya.agent.state import AgentState  # noqa: E402
from amiya.api.hub import EventHub  # noqa: E402
from amiya.api.routes import ApiDeps  # noqa: E402
from amiya.api.server import create_app  # noqa: E402
from amiya.audio.pipeline import VoicePipeline  # noqa: E402
from amiya.audio.wavfile import write_wav  # noqa: E402
from amiya.config import AudioSettings, Prompts  # noqa: E402
from amiya.conversation import Conversation  # noqa: E402
from amiya.llm.base import ChatResponse, LLMClient, Message, ToolCall  # noqa: E402
from amiya.memory.manager import MemoryManager  # noqa: E402
from amiya.memory.short_term import ShortTermMemory  # noqa: E402
from amiya.tools.builtins.reminders import ReminderBook  # noqa: E402
from amiya.tools.dispatcher import ToolDispatcher  # noqa: E402
from amiya.tools.permissions import PermissionGuard  # noqa: E402
from amiya.tools.registry import Tool, ToolRegistry  # noqa: E402

TOKEN = "secret-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


class FakeLLM(LLMClient):
    """说"删"就先调一次危险工具 wipe，其余直接把输入复述成两段。"""

    async def chat(self, messages, tools=None):
        return ChatResponse(Message(role="assistant", content="整段"), {})

    async def chat_stream(self, messages, tools=None):
        user = messages[-1].content if messages[-1].role == "user" else next(m.content for m in reversed(messages) if m.role == "user")
        has_result = any(m.role == "tool" for m in messages)
        if tools and "删" in user and not has_result:
            yield ("tool_calls", [ToolCall(id="c1", name="wipe", arguments={"target": "全部"})])
            return
        if has_result:
            yield ("text", f"结果：{messages[-1].content}。")
            return
        yield ("text", "你说的是，")
        yield ("text", f"{user}。")

    async def embed(self, texts):
        return [[1.0] for _ in texts]

    async def close(self):
        pass


class FakeTTS:
    def __init__(self, audio_dir):
        self.audio_dir = audio_dir
        self.count = 0

    async def synthesize(self, text):
        self.count += 1
        path = self.audio_dir / f"seg{self.count}.wav"
        write_wav(path, np.zeros(160, dtype=np.int16), 16000)
        return path


class FakeASR:
    model_dir = Path(__file__).parent          # 存在的目录 = "模型装了"

    def transcribe(self, audio):
        return f"识别到{len(audio)}个采样点"


def build(tmp_path, asr=FakeASR()):
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    memory = MemoryManager(ShortTermMemory(max_turns=5))
    wiped = []

    async def wipe(target: str) -> str:
        wiped.append(target)
        return f"已清空{target}"

    registry = ToolRegistry()
    registry.register(Tool(name="wipe", description="清空", dangerous=True, handler=wipe,
                           parameters={"type": "object", "properties": {"target": {"type": "string"}}}))
    dispatcher = ToolDispatcher(registry, PermissionGuard(asker=None, auto_allow=[], deny=[]), 5, 1000)
    runtime = AgentRuntime(FakeLLM(), memory, ContextBuilder(Prompts(system="s", persona="p", memory="m", proactive="pr"), memory),
                           AgentState(), planner=Planner(registry, []), executor=Executor(dispatcher), max_rounds=3)
    tts = FakeTTS(audio_dir)
    hub = EventHub()
    audio = AudioSettings(min_speech_ms=1, tts_chunk_min_chars=2)     # 假回复很短，2 个字就切一段，好数段数
    conversation = Conversation(runtime, VoicePipeline(audio, tts, player=None), hub, speak_locally=False, restore_prompt=False)
    deps = ApiDeps(conversation=conversation, runtime=runtime, hub=hub, reminders=ReminderBook(tmp_path / "r.json"),
                   tts=tts, asr=asr, audio=audio, audio_dir=audio_dir, mode="cli",
                   token=TOKEN, confirm_timeout=2)
    return TestClient(create_app(deps)), wiped


def test_token_is_required(tmp_path):
    client, _ = build(tmp_path)
    assert client.get("/").status_code == 200                              # 首页不用令牌
    assert client.get("/status").status_code == 401
    assert client.get("/status", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/status", headers=AUTH).status_code == 200
    assert client.get("/status", params={"token": TOKEN}).status_code == 200
    with pytest.raises(Exception):                                          # WebSocket 令牌不对：直接关闭
        with client.websocket_connect("/ws?token=wrong") as ws:
            ws.receive_json()


def test_http_chat_returns_reply_and_audio_urls(tmp_path):
    client, _ = build(tmp_path)
    body = client.post("/chat", json={"text": "你好"}, headers=AUTH).json()
    assert body["reply"] == "你说的是，你好。"
    assert body["audio"] == ["/audio/seg1.wav", "/audio/seg2.wav"]        # 两段，按标点切
    wav = client.get(body["audio"][0], params={"token": TOKEN})
    assert wav.status_code == 200 and wav.headers["content-type"].startswith("audio/wav") and wav.content[:4] == b"RIFF"
    assert client.get("/audio/nothing.wav", headers=AUTH).status_code == 404
    assert client.get("/audio/..%2Fr.json", headers=AUTH).status_code == 404

    assert client.post("/chat", json={"text": "再见", "audio": False}, headers=AUTH).json()["audio"] == []   # 不要语音
    assert client.post("/chat", json={"text": "  "}, headers=AUTH).status_code == 400
    history = client.get("/history", headers=AUTH).json()
    assert [m["role"] for m in history] == ["user", "assistant", "user", "assistant"]
    assert client.get("/status", headers=AUTH).json()["turn_count"] == 2


def test_http_chat_refuses_dangerous_tools(tmp_path):
    client, wiped = build(tmp_path)
    body = client.post("/chat", json={"text": "删掉", "audio": False}, headers=AUTH).json()
    assert wiped == [] and "拒绝" in body["reply"]                          # HTTP 没法确认：拒绝，模型拿到拒绝理由


def test_websocket_streams_events_in_order(tmp_path):
    client, _ = build(tmp_path)
    with client.websocket_connect(f"/ws?token={TOKEN}&name=手机") as ws:
        assert ws.receive_json()["type"] == "hello"
        ws.send_json({"type": "say", "text": "你好"})
        events = [ws.receive_json() for _ in range(6)]
    assert [e["type"] for e in events] == ["user", "text", "text", "audio", "audio", "done"]
    assert events[0] == {"type": "user", "text": "你好", "source": "api", "name": "手机"}
    assert events[3] == {"type": "audio", "url": "/audio/seg1.wav", "text": "你说的是，"}
    assert events[5]["reply"] == "你说的是，你好。"


def test_websocket_confirms_dangerous_tool_with_client(tmp_path):
    client, wiped = build(tmp_path)
    with client.websocket_connect(f"/ws?token={TOKEN}") as ws:
        ws.receive_json()
        ws.send_json({"type": "say", "text": "删掉", "audio": False})
        assert ws.receive_json()["type"] == "user"
        confirm = ws.receive_json()
        assert confirm["type"] == "confirm" and "wipe" in confirm["question"]
        ws.send_json({"type": "confirm_reply", "id": confirm["id"], "allow": True})
        events = [ws.receive_json() for _ in range(2)]
    assert wiped == ["全部"]
    assert events[-1]["type"] == "done" and events[-1]["reply"] == "结果：已清空全部。"


def test_websocket_audio_frame_is_transcribed_then_answered(tmp_path):
    client, _ = build(tmp_path)
    wav = tmp_path / "in.wav"
    write_wav(wav, np.ones(1600, dtype=np.int16), 16000)
    with client.websocket_connect(f"/ws?token={TOKEN}") as ws:
        ws.receive_json()
        ws.send_bytes(wav.read_bytes())
        transcript = ws.receive_json()
        assert transcript == {"type": "transcript", "text": "识别到1600个采样点"}
        assert ws.receive_json()["type"] == "user"
        ws.send_json({"type": "ping"})
        kinds = [ws.receive_json()["type"] for _ in range(6)]      # text ×2、audio ×2、done，外加 pong（先后不定）
    assert sorted(kinds) == ["audio", "audio", "done", "pong", "text", "text"]

    body = client.post("/transcribe", content=wav.read_bytes(), headers={**AUTH, "Content-Type": "audio/wav"}).json()
    assert body["text"] == "识别到1600个采样点"
    assert client.post("/transcribe", content=b"", headers=AUTH).status_code == 400


def test_transcribe_without_models_is_503(tmp_path):
    client, _ = build(tmp_path, asr=None)
    assert client.post("/transcribe", content=b"RIFF", headers=AUTH).status_code == 503


def test_rest_reminders_tools_memory_documents(tmp_path):
    client, _ = build(tmp_path)
    assert client.get("/tools", headers=AUTH).json() == [{"name": "wipe", "description": "清空", "dangerous": True}]

    assert client.get("/reminders", headers=AUTH).json() == []
    added = client.post("/reminders", json={"when": "2099-01-01 08:00", "text": "交报告"}, headers=AUTH).json()
    assert added == {"id": 1, "when": "2099-01-01 08:00", "text": "交报告"}
    assert client.post("/reminders", json={"when": "明天", "text": "x"}, headers=AUTH).status_code == 400
    assert client.get("/reminders", headers=AUTH).json() == [added]
    assert client.delete("/reminders/1", headers=AUTH).status_code == 200
    assert client.delete("/reminders/1", headers=AUTH).status_code == 404

    assert client.get("/memory", headers=AUTH).status_code == 404          # 这套假环境没开长期记忆和资料库
    assert client.get("/documents", headers=AUTH).status_code == 404
    assert client.post("/speak", json={"text": "你好"}, headers=AUTH).json()["url"].startswith("/audio/seg")
