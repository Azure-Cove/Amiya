"""音频测试：用假组件验证 listen_once 的三阶段流程，以及 SpeechStream 的切段与流水线。"""

import asyncio
import time

import numpy as np

from amiya.audio.pipeline import VoicePipeline
from amiya.audio.speech_stream import SpeechStream
from amiya.config import AudioSettings


# ---------- 语音输入：listen_once ----------

class FakeRecorder:
    def __init__(self):
        self.count = 0

    def start(self):
        pass

    def stop(self):
        pass

    def read_frame(self):
        self.count += 1
        return np.full(480, self.count, dtype=np.int16)


class FakeWakeWord:
    def detect(self, frame):
        return frame[0] >= 3      # 第 3 帧唤醒

    def reset(self):
        pass


class FakeVAD:
    def is_speech(self, frame):
        return frame[0] <= 5      # 第 4、5 帧有语音，之后静音


class FakeASR:
    def __init__(self):
        self.received = None

    def transcribe(self, audio):
        self.received = audio
        return "你好"


def test_listen_once_wake_record_transcribe():
    audio = AudioSettings(frame_ms=30, silence_timeout_ms=60, max_speech_ms=15000)
    asr = FakeASR()
    pipeline = VoicePipeline(audio, FakeRecorder(), FakeWakeWord(), FakeVAD(), asr, tts=None, player=None)

    assert pipeline.listen_once() == "你好"
    # 唤醒后录到第 4、5（语音）、6、7（两帧静音 = 60ms）共 4 帧
    assert asr.received.shape == (480 * 4,)


# ---------- 语音输出：SpeechStream ----------

class FakeTTS:
    """把"合成"记进日志，返回文字本身当作文件路径。"""
    def __init__(self, log):
        self.log = log

    async def synthesize(self, text):
        self.log.append(("synth_start", text))
        await asyncio.sleep(0.05)
        self.log.append(("synth_end", text))
        return text


class FakePlayer:
    def __init__(self, log):
        self.log = log

    def play(self, wav_path):
        self.log.append(("play_start", wav_path))
        time.sleep(0.05)
        self.log.append(("play_end", wav_path))


def _speak_pieces(pieces, min_chars):
    """把 pieces 逐个喂进一条新的 SpeechStream，返回事件日志。"""
    log = []

    async def go():
        stream = SpeechStream(FakeTTS(log), FakePlayer(log), min_chars)
        for piece in pieces:
            stream.feed(piece)
        await stream.finish()

    asyncio.run(go())
    return log


def _chunks(log):
    return [t for kind, t in log if kind == "synth_start"]


def test_speech_stream_chunking():
    # 文字是几个字几个字到的，切段结果和一次性给完全一样
    assert _chunks(_speak_pieces(["博士，今", "天天气不错，记得", "带外套。"], 6)) == ["博士，今天天气不错，", "记得带外套。"]
    assert _chunks(_speak_pieces(["好的。"], 6)) == ["好的。"]                 # 整体太短也要播
    assert _chunks(_speak_pieces(["你好呀"], 6)) == ["你好呀"]                 # 没有标点，结束时整段播
    assert _chunks(_speak_pieces([""], 6)) == []
    assert _chunks(_speak_pieces(["请稍等……我看看。"], 4)) == ["请稍等…", "我看看。"]   # 连续标点的后半个丢掉
    assert _chunks(_speak_pieces(["第一行很长很长很长\n第二行"], 6)) == ["第一行很长很长很长", "第二行"]   # 换行也切


def test_speech_stream_overlaps_synthesis_and_playback():
    log = _speak_pieces(["第一段。第二段。第三段。"], 2)

    plays = [t for kind, t in log if kind == "play_start"]
    assert plays == ["第一段。", "第二段。", "第三段。"]          # 播放顺序正确
    # 第二段在第一段播完之前就已经开始合成
    assert log.index(("synth_start", "第二段。")) < log.index(("play_end", "第一段。"))
