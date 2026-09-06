"""唤醒词监听：待机听"阿米娅"，再录到博士说完。listen_mode 为 wake 时使用；接口保留，默认不用。

待机时两条路并行：
  快路：每帧喂给关键词模型，命中就立刻进入录音（不用等博士说完）
  稳路（wake_by_asr）：用 VAD 切出博士说的每句话，说完后交给识别，识别文字开头是唤醒词就算唤醒；
        这时后面的命令已经识别出来了，直接用；如果只叫了名字，就应一句再等命令
唤醒后的两种情况，都在 _record_utterance() 里：
  博士连着往下说："阿米娅，帮我查邮箱"。唤醒命中时立刻有人声，她不插话，录到说完为止。
    检测有几百毫秒延迟，所以命中时会带上之前 pre_roll_ms 的音频，识别结果开头的"阿米娅"再去掉。
  博士说完"阿米娅"停住了。ack_after_silence_ms 内没人声，她应一句"我在"，然后等博士开口。
关键词模型对真人声音实测不可靠（2026-09-06），所以默认用 push_to_talk.py。
"""

import asyncio
import logging
from collections import deque
from pathlib import Path
from typing import Awaitable, Callable

import numpy as np

from amiya.audio.asr import SpeechRecognizer
from amiya.audio.player import AudioPlayer
from amiya.audio.recorder import Recorder
from amiya.audio.utterance import transcribe_frames
from amiya.audio.vad import VoiceActivityDetector
from amiya.audio.wake_word import WakeWordDetector, split_wake_word
from amiya.config import AudioSettings

logger = logging.getLogger(__name__)


class WakeWordListener:

    def __init__(
        self,
        audio: AudioSettings,
        recorder: Recorder,
        wake_word: WakeWordDetector,
        vad: VoiceActivityDetector,
        asr: SpeechRecognizer,
        player: AudioPlayer,
        ack_wav: Path | None = None,                             # 预先合成好的"我在"，None 表示不应答
        speak: Callable[[str], Awaitable[None]] | None = None,   # 语音确认时把问题念出来，由 main.py 注入
    ):
        self.audio = audio
        self.recorder = recorder
        self.wake_word = wake_word
        self.vad = vad
        self.asr = asr
        self.player = player
        self.ack_wav = ack_wav
        self.speak = speak

    def banner(self) -> str:
        return (f"语音模式已就绪（唤醒词）：说「{'」或「'.join(self.audio.wake_words)}」唤醒我。Ctrl+C 退出。\n"
                f"麦克风：{self.recorder.device_name()}（在 configs/audio.yaml 的 input_device 里改）")

    def start(self) -> None:
        pass                        # 麦克风在每次 listen() 里开关

    def stop(self) -> None:
        pass

    def listen(self) -> str:
        """待机直到听到唤醒词，接着拿到博士的那句话，返回去掉唤醒词后的文字；没人说话返回空串。"""
        audio = self.audio
        frame_ms = audio.frame_ms
        words = audio.wake_words + audio.wake_word_variants
        self.recorder.start()
        try:
            recent: deque[np.ndarray] = deque(maxlen=max(1, audio.pre_roll_ms // frame_ms))
            utterance: list[np.ndarray] = []      # 稳路正在攒的这句话
            speech_ms = silence_ms = 0
            self.vad.reset()
            while True:
                frame = self.recorder.read_frame()
                recent.append(frame)

                if self.wake_word.detect(frame):
                    self.wake_word.reset()
                    logger.info("检测到唤醒词（关键词模型）")
                    text = self._record_utterance(list(recent), allow_ack=True, wait_ms=audio.ack_wait_ms)
                    return split_wake_word(text, words)[1]

                if not audio.wake_by_asr:
                    continue
                if self.vad.is_speech(frame):
                    if not utterance:
                        utterance.extend(recent)           # 一句话开始：带上前面的预留帧
                    else:
                        utterance.append(frame)
                    speech_ms += frame_ms
                    silence_ms = 0
                elif utterance:
                    utterance.append(frame)
                    silence_ms += frame_ms
                    if silence_ms >= audio.silence_timeout_ms or len(utterance) * frame_ms >= audio.max_speech_ms:
                        if speech_ms >= audio.min_speech_ms:
                            heard = self.asr.transcribe(np.concatenate(utterance))
                            woke, command = split_wake_word(heard, words)
                            logger.info("待机识别：「%s」%s", heard, " -> 唤醒" if woke else "")
                            if woke:
                                self.wake_word.reset()
                                if command:
                                    return command                     # 一口气把命令也说了
                                text = self._record_utterance([], allow_ack=True, wait_ms=audio.ack_wait_ms)
                                return split_wake_word(text, words)[1]  # 只叫了名字：应答后等命令
                        utterance = []
                        speech_ms = silence_ms = 0
        finally:
            self.recorder.stop()

    def listen_reply(self) -> str:
        """不等唤醒词，直接录一句话并识别。用于她提问后听博士的回答。"""
        self.recorder.start()
        try:
            return self._record_utterance([], allow_ack=False, wait_ms=self.audio.confirm_timeout_ms)
        finally:
            self.recorder.stop()

    def _record_utterance(self, frames: list[np.ndarray], allow_ack: bool, wait_ms: int) -> str:
        """从现在开始录，直到博士说完一句话，然后识别。frames 是已经拿到的开头几帧（不参与人声统计）。

        等 wait_ms 毫秒都没人开口就放弃返回空串。allow_ack 为真时，开头静音超过 ack_after_silence_ms
        会先应一句"我在"再继续等。
        """
        audio = self.audio
        frame_ms = audio.frame_ms
        self.vad.reset()
        heard_speech = False
        acked = False
        speech_ms = silence_ms = total_ms = 0
        while True:
            frame = self.recorder.read_frame()
            frames.append(frame)
            total_ms += frame_ms
            if self.vad.is_speech(frame):
                heard_speech = True
                speech_ms += frame_ms
                silence_ms = 0
            else:
                silence_ms += frame_ms

            if heard_speech and silence_ms >= audio.silence_timeout_ms:
                break                                                       # 说完了
            if total_ms >= audio.max_speech_ms:
                break                                                       # 太长，强制截断
            if not heard_speech and allow_ack and not acked and self.ack_wav and silence_ms >= audio.ack_after_silence_ms:
                self.player.play(self.ack_wav)                              # 博士停住了：应一句"我在"
                self.recorder.drain()                                       # 播放期间录到的回声丢掉
                frames.clear()
                total_ms = silence_ms = 0
                acked = True
                continue
            if not heard_speech and silence_ms >= wait_ms:
                logger.info("等了 %d 毫秒没人说话，放弃", wait_ms)
                return ""

        if speech_ms < audio.min_speech_ms:
            logger.info("录到的人声只有 %d 毫秒，忽略", speech_ms)
            return ""
        result = transcribe_frames(audio, self.asr, frames)
        print(result.note, flush=True)
        return result.text

    async def ask_by_voice(self, question: str) -> bool:
        """语音模式下的危险操作确认：她把问题说出来，听博士回答，含肯定词且不含否定词才算同意。"""
        if self.speak is not None:
            await self.speak(question)
        answer = await asyncio.to_thread(self.listen_reply)
        agreed = any(w in answer for w in self.audio.confirm_words) and not any(w in answer for w in self.audio.deny_words)
        logger.info("语音确认：博士说「%s」 -> %s", answer, "同意" if agreed else "拒绝")
        return agreed
