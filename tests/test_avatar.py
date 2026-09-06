"""虚拟形象的测试：情绪标签过滤、操偶的脸与口型、对话入口切表情。VTube Studio 用假的，不联网。"""

import asyncio
from pathlib import Path

import numpy as np

from amiya.agent.state import AgentState
from amiya.api.hub import EventHub
from amiya.audio.pipeline import VoicePipeline
from amiya.audio.wavfile import write_wav
from amiya.avatar.emotion import EmotionTagFilter
from amiya.avatar.puppeteer import Puppeteer
from amiya.config import AudioSettings, AvatarSettings, VTubeSettings
from amiya.conversation import Conversation
from amiya.memory.manager import MemoryManager
from amiya.memory.short_term import ShortTermMemory

KNOWN = {"开心", "平静", "难过"}
SETTINGS = AvatarSettings(vtube=VTubeSettings(fps=10, mouth_gain=1.0, idle_sway=False), default_emotion="平静",
                          emotions={"平静": {"MouthSmile": 0.5, "Brows": 0.5, "MouthOpen": 0.0},
                                    "开心": {"MouthSmile": 1.0, "FaceAngleZ": 6.0},
                                    "惊讶": {"MouthOpen": 0.3}})


def run_filter(pieces, known=KNOWN):
    f = EmotionTagFilter(known)
    out, emotions = [], []
    for piece in pieces:
        emotion, text = f.feed(piece)
        if emotion:
            emotions.append(emotion)
        out.append(text)
    out.append(f.flush())
    return emotions, "".join(out)


def test_emotion_tag_filter():
    assert run_filter(["【开心】博士，", "早上好。"]) == (["开心"], "博士，早上好。")
    assert run_filter(["【", "开", "心】博士"]) == (["开心"], "博士")                  # 标签被切成几片也能拼回来
    assert run_filter(["博士，早上好。"]) == ([], "博士，早上好。")                    # 没有标签：原样放行
    assert run_filter(["【生气】哼。"]) == ([], "【生气】哼。")                          # 不认识的标签不动
    assert run_filter(["【开心的一天开始了，博士"]) == ([], "【开心的一天开始了，博士")   # 攒太长了还没闭合：放弃等待
    assert run_filter(["你好"], known=set()) == ([], "你好")
    assert run_filter(["", "【平静】", "嗯。"]) == (["平静"], "嗯。")


class FakeVTS:
    def __init__(self): self.sent = []
    async def set_parameters(self, values): self.sent.append(dict(values))


def test_puppeteer_face_merges_emotion_and_mouth(tmp_path):
    puppet = Puppeteer(FakeVTS(), SETTINGS)
    assert puppet.face(0.0) == {"MouthSmile": 0.5, "Brows": 0.5, "MouthOpen": 0.0}      # 默认情绪
    puppet.set_emotion("开心")
    assert puppet.face(0.0) == {"MouthSmile": 1.0, "Brows": 0.5, "MouthOpen": 0.0, "FaceAngleZ": 6.0}   # 叠在默认之上
    puppet.set_emotion("不存在")
    assert puppet.emotion == "开心"

    wav = tmp_path / "a.wav"
    samples = np.concatenate([np.zeros(1600), np.full(1600, 8000), np.zeros(1600)]).astype(np.int16)   # 0.3 秒：静-响-静
    write_wav(wav, samples, 16000)

    async def go():
        task = asyncio.create_task(puppet.lipsync(wav))
        await asyncio.sleep(0.01)
        start = puppet._mouth_started
        quiet, loud, done = puppet.mouth_at(start + 0.05), puppet.mouth_at(start + 0.15), puppet.mouth_at(start + 0.5)
        await task
        return quiet, loud, done
    quiet, loud, done = asyncio.run(go())
    assert quiet == 0.0 and loud == 1.0 and done == 0.0                                   # 响的那段嘴张到最大
    assert puppet.mouth_at(0.0) == 0.0 and puppet._mouth_levels == []                      # 说完清空
    puppet.set_emotion("惊讶")
    assert puppet.face(0.0)["MouthOpen"] == 0.3                                            # 预设的最小开度


def test_puppeteer_smooths_transitions_between_emotions():
    settings = AvatarSettings(vtube=VTubeSettings(idle_sway=False, transition_seconds=0.3, mouth_smoothing_seconds=0.0),
                              default_emotion="平静", emotions=SETTINGS.emotions)
    puppet = Puppeteer(FakeVTS(), settings)
    assert puppet.face(0.0, dt=0.05)["MouthSmile"] == 0.5                                  # 第一帧直接站在目标上
    puppet.set_emotion("开心")
    first = puppet.face(0.05, dt=0.05)["MouthSmile"]
    second = puppet.face(0.10, dt=0.05)["MouthSmile"]
    assert 0.5 < first < second < 1.0                                                      # 一帧一帧朝 1.0 走，不跳
    assert abs(puppet.face(2.0, dt=1.9)["MouthSmile"] - 1.0) < 0.01                        # 时间够长就到位
    assert puppet.face(2.0)["FaceAngleZ"] == 6.0                                           # 不给 dt：直接到位


def test_puppeteer_loop_keeps_sending_until_cancelled():
    vts = FakeVTS()
    puppet = Puppeteer(vts, SETTINGS)

    async def go():
        task = asyncio.create_task(puppet.run_forever())
        await asyncio.sleep(0.35)
        task.cancel()
    asyncio.run(go())
    assert 2 <= len(vts.sent) <= 5 and all("MouthSmile" in p for p in vts.sent)          # 10 fps 跑 0.35 秒


class TaggingRuntime:
    """假的 AgentRuntime：回复带情绪标签，分几片流出。"""
    def __init__(self):
        self.memory = MemoryManager(ShortTermMemory(3))
        self.state = AgentState()

    async def handle_input(self, text):
        for piece in ["【开", "心】博士", "，你好。"]:
            yield piece


def test_conversation_strips_tag_sets_emotion_and_publishes_event():
    class Sub:
        def __init__(self): self.events = []
        def send(self, event): self.events.append(event)
    hub, sub = EventHub(), Sub()
    hub.clients.add(sub)
    puppet = Puppeteer(FakeVTS(), SETTINGS)
    conversation = Conversation(TaggingRuntime(), VoicePipeline(AudioSettings(), tts=None, player=None), hub,
                                speak_locally=False, restore_prompt=False, emotion_names={"开心"}, avatar=puppet)
    reply = asyncio.run(conversation.respond("早", source="api", name="pc"))
    assert reply == "博士，你好。" and puppet.emotion == "开心"
    kinds = [e["type"] for e in sub.events]
    assert kinds == ["user", "emotion", "text", "text", "done"]                            # 标签变成 emotion 事件，文字里没有它
    assert sub.events[1] == {"type": "emotion", "value": "开心"} and "【" not in "".join(e.get("piece", "") for e in sub.events)
