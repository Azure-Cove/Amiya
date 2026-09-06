"""音频测试：用假组件验证流水线的唤醒、停顿应答、端点检测、语音确认，以及 SpeechStream。不需要麦克风和模型。

假音频帧的约定：frame[0] == 9 表示这一帧命中唤醒词，frame[0] == 1 表示有人声，0 表示静音。
"""

import asyncio
import time

import numpy as np

from amiya.audio.pipeline import VoicePipeline
from amiya.audio.speech_stream import SpeechStream
from amiya.config import AudioSettings

FRAME = 512
WAKE, SPEECH, SILENCE = 9, 1, 0


def _frame(kind: int) -> np.ndarray:
    return np.full(FRAME, kind, dtype=np.int16)


class FakeRecorder:
    """按脚本吐帧，脚本用完后一直吐静音。"""
    def __init__(self, script):
        self.script = [_frame(k) for k in script]
        self.started = 0

    def start(self):
        self.started += 1

    def stop(self):
        pass

    def drain(self):
        pass

    def read_frame(self):
        return self.script.pop(0) if self.script else _frame(SILENCE)


class FakeWakeWord:
    def detect(self, frame):
        return frame[0] == WAKE

    def reset(self):
        pass


class FakeVAD:
    def is_speech(self, frame):
        return frame[0] == SPEECH

    def reset(self):
        pass


class FakeASR:
    def __init__(self, text):
        self.text = text
        self.received = None

    def transcribe(self, audio):
        self.received = audio
        return self.text


class FakePlayer:
    def __init__(self):
        self.played = []

    def play(self, wav_path):
        self.played.append(wav_path)


def _pipeline(script, asr_text="", ack=True):
    # 帧长 32ms：应答等 3 帧静音（96ms），说完等 4 帧静音（128ms），放弃等 10 帧（320ms），人声至少 2 帧（64ms）
    audio = AudioSettings(frame_ms=32, pre_roll_ms=64, ack_after_silence_ms=96, silence_timeout_ms=128,
                          ack_wait_ms=320, min_speech_ms=64, max_speech_ms=3200, confirm_timeout_ms=320)
    asr, player = FakeASR(asr_text), FakePlayer()
    pipeline = VoicePipeline(audio, FakeRecorder(script), FakeWakeWord(), FakeVAD(), asr, tts=None, player=player,
                             ack_wav="ack.wav" if ack else None)
    return pipeline, asr, player


# ---------- 语音输入 ----------

def test_wake_then_keep_talking_records_without_ack():
    # "阿米娅，帮我查邮箱"一口气说完：唤醒后立刻有人声，不应答，录到说完
    script = [SILENCE, SILENCE, WAKE] + [SPEECH] * 6 + [SILENCE] * 4
    pipeline, asr, player = _pipeline(script, asr_text="阿米娅，帮我查邮箱")

    assert pipeline.listen_once() == "帮我查邮箱"          # 开头的唤醒词被去掉
    assert player.played == []                              # 没有插话
    assert len(asr.received) == FRAME * (2 + 6 + 4)         # 带了 2 帧预留 + 6 帧人声 + 4 帧静音


def test_wake_then_pause_gets_ack_then_records():
    # 说完"阿米娅"停住：静音超过 96ms 后应一句"我在"，之后博士开口，正常录完
    script = [WAKE] + [SILENCE] * 3 + [SPEECH] * 5 + [SILENCE] * 4
    pipeline, asr, player = _pipeline(script, asr_text="现在几点了")

    assert pipeline.listen_once() == "现在几点了"
    assert player.played == ["ack.wav"]                     # 应答了一次
    assert len(asr.received) == FRAME * (5 + 4)             # 应答前的帧被丢掉，从头攒


def test_wake_then_nobody_speaks_gives_up():
    script = [WAKE] + [SILENCE] * 40
    pipeline, asr, player = _pipeline(script, asr_text="不该被调用")

    assert pipeline.listen_once() == ""
    assert player.played == ["ack.wav"] and asr.received is None    # 应答后等了 320ms 没人说话，没送识别


def test_too_short_speech_is_ignored():
    script = [WAKE] + [SPEECH] * 1 + [SILENCE] * 4                 # 只有 1 帧人声，少于 min_speech_ms
    pipeline, asr, _ = _pipeline(script, asr_text="不该被调用", ack=False)
    assert pipeline.listen_once() == "" and asr.received is None


def test_strip_wake_word_variants():
    pipeline, _, _ = _pipeline([])
    strip = pipeline._strip_wake_word
    assert strip("阿米娅，帮我查邮箱") == "帮我查邮箱"
    assert strip("娅帮我查邮箱") == "帮我查邮箱"
    assert strip("阿米亚。现在几点") == "现在几点"
    assert strip("帮我查邮箱") == "帮我查邮箱"
    assert strip("阿米娅") == ""


def test_ask_by_voice_understands_yes_and_no():
    async def go(answer):
        pipeline, _, _ = _pipeline([SPEECH] * 4 + [SILENCE] * 4, asr_text=answer, ack=False)
        pipeline.speak = _no_speak                          # 不真的合成语音
        return await pipeline.ask_by_voice("可以吗？")

    async def _no_speak(text):
        pass

    assert asyncio.run(go("好的，可以")) is True
    assert asyncio.run(go("不要")) is False
    assert asyncio.run(go("可以，不对，别删")) is False          # 有否定词一律不执行
    assert asyncio.run(go("")) is False                         # 没听到 = 拒绝


# ---------- 语音输出：SpeechStream ----------

class FakeTTS:
    def __init__(self, log):
        self.log = log

    async def synthesize(self, text):
        self.log.append(("synth_start", text))
        await asyncio.sleep(0.05)
        self.log.append(("synth_end", text))
        return text


class LoggingPlayer:
    def __init__(self, log):
        self.log = log

    def play(self, wav_path):
        self.log.append(("play_start", wav_path))
        time.sleep(0.05)
        self.log.append(("play_end", wav_path))


def _speak_pieces(pieces, min_chars):
    log = []

    async def go():
        stream = SpeechStream(FakeTTS(log), LoggingPlayer(log), min_chars)
        for piece in pieces:
            stream.feed(piece)
        await stream.finish()

    asyncio.run(go())
    return log


def _chunks(log):
    return [t for kind, t in log if kind == "synth_start"]


def test_speech_stream_chunking():
    assert _chunks(_speak_pieces(["博士，今", "天天气不错，记得", "带外套。"], 6)) == ["博士，今天天气不错，", "记得带外套。"]
    assert _chunks(_speak_pieces(["好的。"], 6)) == ["好的。"]
    assert _chunks(_speak_pieces(["你好呀"], 6)) == ["你好呀"]
    assert _chunks(_speak_pieces([""], 6)) == []
    assert _chunks(_speak_pieces(["请稍等……我看看。"], 4)) == ["请稍等…", "我看看。"]
    assert _chunks(_speak_pieces(["第一行很长很长很长\n第二行"], 6)) == ["第一行很长很长很长", "第二行"]


def test_speech_stream_overlaps_synthesis_and_playback():
    log = _speak_pieces(["第一段。第二段。第三段。"], 2)
    plays = [t for kind, t in log if kind == "play_start"]
    assert plays == ["第一段。", "第二段。", "第三段。"]
    assert log.index(("synth_start", "第二段。")) < log.index(("play_end", "第一段。"))
