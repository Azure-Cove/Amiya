"""音频测试：用假组件验证按住说话、唤醒词监听、语音确认，以及 SpeechStream。不需要麦克风和模型。

假音频帧的约定：frame[0] == 9 表示这一帧命中唤醒词，frame[0] == 1 表示有人声，0 表示静音。
"""

import asyncio
import threading
import time

import numpy as np

from amiya.audio.pipeline import VoicePipeline
from amiya.audio.push_to_talk import PushToTalkListener
from amiya.audio.speech_stream import SpeechStream, local_sink
from amiya.audio.wake_listener import WakeWordListener
from amiya.audio.wake_word import split_wake_word
from amiya.config import AudioSettings

FRAME = 512
WAKE, SPEECH, SILENCE = 9, 1, 0


def _frame(kind: int) -> np.ndarray:
    return np.full(FRAME, kind, dtype=np.int16)


def _settings(**overrides) -> AudioSettings:
    # 帧长 32ms：应答等 3 帧静音（96ms），说完等 4 帧静音（128ms），放弃等 10 帧（320ms），人声至少 2 帧（64ms）
    base = dict(frame_ms=32, pre_roll_ms=64, ptt_pre_roll_ms=64, ack_after_silence_ms=96, silence_timeout_ms=128,
                ack_wait_ms=320, min_speech_ms=64, max_speech_ms=3200, confirm_timeout_ms=320,
                min_peak=0)      # 假帧的数值只有 0/1/9，音量门槛设为 0
    return AudioSettings(**{**base, **overrides})


# ---------- 假组件 ----------

class FakeRecorder:
    """按脚本吐帧，脚本用完后再吐 60 帧静音，之后报错：免得没唤醒时测试无限等待。"""
    def __init__(self, script):
        self.script = [_frame(k) for k in script]
        self.extra = 60

    def start(self): pass
    def stop(self): pass
    def drain(self): pass          # 脚本代表"之后会说的话"，应答期间的回声在真实录音器里才存在
    def device_name(self): return "假麦克风"

    def read_frame(self):
        if self.script:
            return self.script.pop(0)
        self.extra -= 1
        if self.extra < 0:
            raise TimeoutError("没有唤醒，一直在待机")
        return _frame(SILENCE)

    def read_all(self):
        frames, self.script = self.script, []
        return frames


class FakeWakeWord:
    def detect(self, frame): return frame[0] == WAKE
    def reset(self): pass


class FakeVAD:
    def is_speech(self, frame): return frame[0] == SPEECH
    def reset(self): pass


class FakeASR:
    def __init__(self, text):
        self.text = text
        self.received = None

    def transcribe(self, audio):
        self.received = audio
        return self.text


class FakePlayer:
    def __init__(self): self.played = []
    def play(self, wav_path): self.played.append(wav_path)


class FakeKey:
    """模拟按住：一开始就是按下状态；等待松开时把"按住期间说的话"塞给录音器，然后立刻松开。"""
    key_name = "space"

    def __init__(self, recorder, spoken_frames, held=True):
        self.recorder = recorder
        self.spoken = [_frame(k) for k in spoken_frames]
        self.pressed = threading.Event()
        if held:
            self.pressed.set()
        key = self

        class Released:
            def wait(self, timeout=None):
                key.recorder.script += key.spoken          # 松开的瞬间，把按住期间说的话塞给录音器
                return True
        self.released = Released()

    def stop(self): pass


# ---------- 按住说话 ----------

def _ptt(before_press, while_held, asr_text, **overrides):
    recorder = FakeRecorder(before_press)
    asr = FakeASR(asr_text)
    listener = PushToTalkListener(_settings(**overrides), recorder, asr, FakeKey(recorder, while_held))
    return listener, asr


def test_push_to_talk_keeps_pre_roll_and_everything_while_held():
    listener, asr = _ptt(before_press=[SILENCE] * 10, while_held=[SPEECH] * 8, asr_text="阿米娅，现在几点了")
    assert listener.listen() == "现在几点了"                     # 开头习惯性的唤醒词去掉
    assert len(asr.received) == FRAME * (2 + 8)                  # 按下前只留 2 帧预留 + 按住期间的 8 帧


def test_push_to_talk_ignores_too_short_silent_or_punctuation_only():
    listener, asr = _ptt([], [SPEECH] * 1, "不该被调用")
    assert listener.listen() == "" and asr.received is None      # 太短

    listener, asr = _ptt([], [SPEECH] * 8, "不该被调用", min_peak=500)
    assert listener.listen() == "" and asr.received is None      # 几乎无声（假帧数值只有 1）

    listener, asr = _ptt([], [SPEECH] * 8, "。")
    assert listener.listen() == "" and asr.received is not None  # 识别成一个句号：当作没听清


def test_push_to_talk_listen_ends_after_stop():
    import pytest
    recorder = FakeRecorder([])
    listener = PushToTalkListener(_settings(), recorder, FakeASR(""), FakeKey(recorder, [], held=False))
    listener.stop()                                              # Ctrl+C 之后主循环会调 stop()
    with pytest.raises(EOFError):
        listener.listen()                                        # 等按键的循环必须自己结束，否则进程退不掉


# ---------- 唤醒词监听 ----------

def _wake(script, asr_text="", ack=True, wake_by_asr=False):
    asr, player = FakeASR(asr_text), FakePlayer()
    listener = WakeWordListener(_settings(wake_by_asr=wake_by_asr), FakeRecorder(script), FakeWakeWord(), FakeVAD(),
                                asr, player, ack_wav="ack.wav" if ack else None)
    return listener, asr, player


def test_wake_then_keep_talking_records_without_ack():
    # "阿米娅，帮我查邮箱"一口气说完：唤醒后立刻有人声，不应答，录到说完
    listener, asr, player = _wake([SILENCE, SILENCE, WAKE] + [SPEECH] * 6 + [SILENCE] * 4, "阿米娅，帮我查邮箱")
    assert listener.listen() == "帮我查邮箱"
    assert player.played == []
    assert len(asr.received) == FRAME * (2 + 6 + 4)              # 2 帧预留 + 6 帧人声 + 4 帧静音


def test_wake_then_pause_gets_ack_then_records():
    listener, asr, player = _wake([WAKE] + [SILENCE] * 3 + [SPEECH] * 5 + [SILENCE] * 4, "现在几点了")
    assert listener.listen() == "现在几点了"
    assert player.played == ["ack.wav"]                          # 停顿超过 96ms：应答了一次
    assert len(asr.received) == FRAME * (5 + 4)                  # 应答前的帧被丢掉，从头攒


def test_wake_then_nobody_speaks_gives_up():
    listener, asr, player = _wake([WAKE] + [SILENCE] * 40, "不该被调用")
    assert listener.listen() == ""
    assert player.played == ["ack.wav"] and asr.received is None


def test_wake_too_short_speech_is_ignored():
    listener, asr, _ = _wake([WAKE] + [SPEECH] * 1 + [SILENCE] * 4, "不该被调用", ack=False)
    assert listener.listen() == "" and asr.received is None


def test_asr_path_wakes_when_keyword_model_misses():
    listener, asr, player = _wake([SILENCE] * 2 + [SPEECH] * 6 + [SILENCE] * 5, "阿米娅，帮我查邮箱", wake_by_asr=True)
    assert listener.listen() == "帮我查邮箱"
    assert player.played == []
    # 这句话 = 人声开始时的 2 帧预留（含第一帧人声）+ 之后 5 帧人声 + 判定说完所需的 4 帧静音
    assert len(asr.received) == FRAME * (2 + 5 + 4)


def test_asr_path_only_name_then_ack_and_listen():
    listener, asr, player = _wake([SPEECH] * 4 + [SILENCE] * 8 + [SPEECH] * 5 + [SILENCE] * 4, "阿米娅", wake_by_asr=True)
    assert listener.listen() == ""                               # 第二句识别出来也是"阿米娅"，去掉后为空
    assert player.played == ["ack.wav"]                          # 但应答确实发生了


def test_asr_path_ignores_sentences_without_wake_word():
    listener, asr, _ = _wake([SPEECH] * 6 + [SILENCE] * 5, "今天天气不错", wake_by_asr=True)
    try:
        listener.listen()
        assert False, "不该唤醒"
    except TimeoutError:
        pass
    assert asr.received is not None                              # 这句话确实被识别过一次


def test_split_wake_word_variants():
    words = AudioSettings().wake_words + AudioSettings().wake_word_variants
    assert split_wake_word("阿米娅，帮我查邮箱", words) == (True, "帮我查邮箱")
    assert split_wake_word("娅帮我查邮箱", words) == (True, "帮我查邮箱")
    assert split_wake_word("阿米亚。现在几点", words) == (True, "现在几点")
    assert split_wake_word("帮我查邮箱", words) == (False, "帮我查邮箱")
    assert split_wake_word("阿米娅", words) == (True, "")


def test_ask_by_voice_understands_yes_and_no():
    def ask(answer):
        listener, _, _ = _wake([SPEECH] * 4 + [SILENCE] * 4, answer, ack=False)
        return asyncio.run(listener.ask_by_voice("可以吗？"))    # speak 为 None：不真的合成语音

    assert ask("好的，可以") is True
    assert ask("不要") is False
    assert ask("可以，不对，别删") is False                       # 有否定词一律不执行
    assert ask("") is False                                     # 没听到 = 拒绝


# ---------- 主循环用 listener 的方式 ----------

def test_run_forever_uses_listener_and_stops_on_eof():
    class OneShotListener:
        def __init__(self): self.log = []
        def banner(self): return "假监听器"
        def start(self): self.log.append("start")
        def stop(self): self.log.append("stop")
        def listen(self):
            if "listened" in self.log:
                raise EOFError
            self.log.append("listened")
            return ""                                           # 空文本：主循环应跳过，不调模型

    class NoConversation:
        async def respond(self, text, source="terminal"):
            raise AssertionError("不该被调用")

    listener = OneShotListener()
    asyncio.run(VoicePipeline(_settings(), tts=None, player=None).run_forever(NoConversation(), listener))
    assert listener.log == ["start", "listened", "stop"]


# ---------- 语音输出：SpeechStream ----------

class FakeTTS:
    def __init__(self, log): self.log = log

    async def synthesize(self, text):
        self.log.append(("synth_start", text))
        await asyncio.sleep(0.05)
        self.log.append(("synth_end", text))
        return text


class LoggingPlayer:
    def __init__(self, log): self.log = log

    def play(self, wav_path):
        self.log.append(("play_start", wav_path))
        time.sleep(0.05)
        self.log.append(("play_end", wav_path))


def _speak_pieces(pieces, min_chars):
    log = []

    async def go():
        stream = SpeechStream(FakeTTS(log), local_sink(LoggingPlayer(log)), min_chars)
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
