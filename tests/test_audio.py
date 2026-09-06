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
    """按脚本吐帧，脚本用完后再吐 60 帧静音，之后报错：免得没唤醒时测试无限等待。"""
    def __init__(self, script):
        self.script = [_frame(k) for k in script]
        self.extra = 60

    def start(self):
        pass

    def stop(self):
        pass

    def drain(self):
        pass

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


def _pipeline(script, asr_text="", ack=True, wake_by_asr=False):
    # 帧长 32ms：应答等 3 帧静音（96ms），说完等 4 帧静音（128ms），放弃等 10 帧（320ms），人声至少 2 帧（64ms）
    audio = AudioSettings(frame_ms=32, pre_roll_ms=64, ack_after_silence_ms=96, silence_timeout_ms=128,
                          ack_wait_ms=320, min_speech_ms=64, max_speech_ms=3200, confirm_timeout_ms=320,
                          wake_by_asr=wake_by_asr, min_peak=0)      # 假帧的数值只有 0/1/9，音量门槛设为 0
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


def test_split_wake_word_variants():
    pipeline, _, _ = _pipeline([])
    split = pipeline._split_wake_word
    assert split("阿米娅，帮我查邮箱") == (True, "帮我查邮箱")
    assert split("娅帮我查邮箱") == (True, "帮我查邮箱")
    assert split("阿米亚。现在几点") == (True, "现在几点")
    assert split("帮我查邮箱") == (False, "帮我查邮箱")
    assert split("阿米娅") == (True, "")


def test_asr_path_wakes_when_keyword_model_misses():
    # 关键词模型没命中（脚本里没有 WAKE 帧），但识别出的这句话以"阿米娅"开头：直接拿到命令，不用再录
    script = [SILENCE] * 2 + [SPEECH] * 6 + [SILENCE] * 5
    pipeline, asr, player = _pipeline(script, asr_text="阿米娅，帮我查邮箱", wake_by_asr=True)
    assert pipeline.listen_once() == "帮我查邮箱"
    assert player.played == []
    # 这句话 = 人声开始时的 2 帧预留（含第一帧人声）+ 之后 5 帧人声 + 判定说完所需的 4 帧静音（128ms）
    assert len(asr.received) == FRAME * (2 + 5 + 4)


def test_asr_path_only_name_then_ack_and_listen():
    # 只叫了"阿米娅"：识别路唤醒 -> 停顿 -> 应答 -> 再录命令（第二句的识别结果也是同一个假文本，能验证流程即可）
    script = [SPEECH] * 4 + [SILENCE] * 5 + [SILENCE] * 3 + [SPEECH] * 5 + [SILENCE] * 4
    pipeline, asr, player = _pipeline(script, asr_text="阿米娅", wake_by_asr=True)
    assert pipeline.listen_once() == ""                         # 第二句识别出来也是"阿米娅"，去掉后为空
    assert player.played == ["ack.wav"]                         # 但应答确实发生了


def test_asr_path_ignores_sentences_without_wake_word():
    script = [SPEECH] * 6 + [SILENCE] * 5
    pipeline, asr, _ = _pipeline(script, asr_text="今天天气不错", wake_by_asr=True)
    try:
        pipeline.listen_once()
        assert False, "不该唤醒"
    except TimeoutError:
        pass                                                    # 一直待机直到假录音器耗尽：正确
    assert asr.received is not None                             # 这句话确实被识别过一次


def test_listen_by_key_records_between_two_enters():
    presses = []

    def fake_enter(prompt):
        presses.append(prompt)
        return ""

    pipeline, asr, _ = _pipeline([SPEECH] * 10, asr_text="阿米娅，现在几点了")
    pipeline.read_key = fake_enter
    assert pipeline.listen_by_key() == "现在几点了"        # 开头的唤醒词照样去掉
    assert len(presses) == 2                                # 一次开始、一次结束
    assert len(asr.received) == FRAME * 10                  # 两次回车之间录到的全部送识别

    pipeline, asr, _ = _pipeline([SPEECH] * 1, asr_text="不该被调用")
    pipeline.read_key = fake_enter
    assert pipeline.listen_by_key() == "" and asr.received is None   # 太短忽略

    pipeline, asr, _ = _pipeline([SPEECH] * 10, asr_text="不该被调用")
    pipeline.audio = pipeline.audio.model_copy(update={"min_peak": 500})
    pipeline.read_key = fake_enter
    assert pipeline.listen_by_key() == "" and asr.received is None   # 几乎无声：不送识别，免得幻听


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
