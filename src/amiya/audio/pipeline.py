"""完整语音交互流水线：待机听唤醒词 -> 录一句话 -> 识别 -> 交给 Agent -> 合成 -> 播放。

这个文件把四个输入组件（录音、唤醒、VAD、ASR）和语音输出流（speech_stream.py）串起来。
组件之间只通过 int16 音频帧和字符串交流，互不依赖。

唤醒后的两种情况，都在 _record_utterance() 里：
  - 博士连着往下说："阿米娅，帮我查邮箱"。唤醒命中时立刻有人声，她不插话，录到说完为止。
    检测有几百毫秒延迟，所以命中时会带上之前 pre_roll_ms 的音频，识别结果开头的"阿米娅"再去掉。
  - 博士说完"阿米娅"停住了。ack_after_silence_ms 内没人声，她应一句"我在"，然后等博士开口。

同步 / 异步的分工：
  - listen_once() / listen_reply() 是同步函数：一直在读麦克风，是阻塞操作，调用处放到线程里
  - speak() / ask_by_voice() / run_forever() 是异步函数：调 TTS 走网络
"""

import asyncio
import logging
import re
from collections import deque
from pathlib import Path

import numpy as np

from amiya.audio.asr import SpeechRecognizer
from amiya.audio.player import AudioPlayer
from amiya.audio.recorder import Recorder
from amiya.audio.speech_stream import SpeechStream
from amiya.audio.tts import GsviTtsClient
from amiya.audio.vad import VoiceActivityDetector
from amiya.audio.wake_word import WakeWordDetector
from amiya.config import AudioSettings

logger = logging.getLogger(__name__)


class VoicePipeline:

    def __init__(
        self,
        audio: AudioSettings,
        recorder: Recorder,
        wake_word: WakeWordDetector,
        vad: VoiceActivityDetector,
        asr: SpeechRecognizer,
        tts: GsviTtsClient,
        player: AudioPlayer,
        ack_wav: Path | None = None,       # 预先合成好的"我在"，None 表示不应答
    ):
        self.audio = audio
        self.recorder = recorder
        self.wake_word = wake_word
        self.vad = vad
        self.asr = asr
        self.tts = tts
        self.player = player
        self.ack_wav = ack_wav

    # ---------- 语音输入 ----------

    def listen_once(self) -> str:
        """待机直到听到唤醒词，接着录完一句话并识别，返回去掉唤醒词后的文字；没人说话返回空串。"""
        self.recorder.start()
        try:
            # 阶段一：一帧一帧地喂给唤醒检测，直到命中；同时留着最近 pre_roll_ms 的帧
            recent: deque[np.ndarray] = deque(maxlen=max(1, self.audio.pre_roll_ms // self.audio.frame_ms))
            while True:
                frame = self.recorder.read_frame()
                recent.append(frame)
                if self.wake_word.detect(frame):
                    break
            self.wake_word.reset()
            logger.info("检测到唤醒词")
            # 阶段二、三：录到说完，识别
            text = self._record_utterance(list(recent), allow_ack=True, wait_ms=self.audio.ack_wait_ms)
        finally:
            self.recorder.stop()
        return self._strip_wake_word(text)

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
        text = self.asr.transcribe(np.concatenate(frames))
        logger.info("识别结果：%s", text)
        return text

    def _strip_wake_word(self, text: str) -> str:
        """去掉识别结果开头的唤醒词（含常见的误识别写法）和紧跟的标点。"""
        words = sorted(self.audio.wake_words + self.audio.wake_word_variants, key=len, reverse=True)
        pattern = r"^[\s，,。.！!？?、]*(?:" + "|".join(re.escape(w) for w in words) + r")[\s，,。.！!？?、]*"
        return re.sub(pattern, "", text, count=1).strip()

    # ---------- 语音输出 ----------

    def start_speaking(self) -> SpeechStream:
        """开一条新的语音输出流。之后用 feed() 喂文字，最后 await finish()。"""
        return SpeechStream(self.tts, self.player, self.audio.tts_chunk_min_chars)

    async def speak(self, text: str) -> None:
        """把一段现成的文字合成并播放完（文字不是流式到达时的简写）。"""
        stream = self.start_speaking()
        stream.feed(text)
        await stream.finish()

    async def ask_by_voice(self, question: str) -> bool:
        """语音模式下的危险操作确认：她把问题说出来，听博士回答，含肯定词且不含否定词才算同意。"""
        await self.speak(question)
        answer = await asyncio.to_thread(self.listen_reply)
        agreed = any(w in answer for w in self.audio.confirm_words) and not any(w in answer for w in self.audio.deny_words)
        logger.info("语音确认：博士说「%s」 -> %s", answer, "同意" if agreed else "拒绝")
        return agreed

    # ---------- 主循环 ----------

    async def run_forever(self, runtime) -> None:
        """语音模式主循环。runtime 是 AgentRuntime，负责"想"这一步。"""
        banner = f"语音模式已就绪，说「{'」或「'.join(self.audio.wake_words)}」唤醒我。Ctrl+C 退出。"
        logger.info(banner)
        print(banner)       # INFO 日志不上屏，这一句必须让博士看见
        while True:
            user_text = await asyncio.to_thread(self.listen_once)
            if not user_text:
                continue
            print(f"博士> {user_text}")
            print("阿米娅> ", end="", flush=True)
            speaker = self.start_speaking()
            async for piece in runtime.handle_input(user_text):   # 模型每出几个字就喂给语音流
                print(piece, end="", flush=True)
                speaker.feed(piece)
            print()
            await speaker.finish()
