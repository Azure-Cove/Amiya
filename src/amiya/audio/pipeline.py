"""完整语音交互流水线：唤醒 -> 录一句话 -> 识别 -> 交给 Agent -> 合成 -> 播放。

这个文件把四个输入组件（录音、唤醒、VAD、ASR）和语音输出流（speech_stream.py）串起来。
组件之间只通过 int16 音频帧和字符串交流，互不依赖。

同步 / 异步的分工：
  - listen_once() 是同步函数：它一直在读麦克风，是阻塞操作
  - run_forever() 里用 asyncio.to_thread 把 listen_once 放进线程，等它返回
  - 语音输出走 SpeechStream：模型生成、语音合成、播放三步同时进行
"""

import asyncio
import logging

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
    ):
        self.audio = audio
        self.recorder = recorder
        self.wake_word = wake_word
        self.vad = vad
        self.asr = asr
        self.tts = tts
        self.player = player

    def listen_once(self) -> str:
        """阻塞监听麦克风：等到唤醒词，录完一句话，返回识别出的文字。"""
        frame_ms = self.audio.frame_ms
        self.recorder.start()
        try:
            # 阶段一：一帧一帧地喂给唤醒检测，直到命中
            while True:
                frame = self.recorder.read_frame()
                if self.wake_word.detect(frame):
                    break
            self.wake_word.reset()
            logger.info("检测到唤醒词，开始录音")

            # 阶段二：持续录音，直到连续静音超过阈值，或达到最长时长
            frames: list[np.ndarray] = []
            silence_ms = 0
            while len(frames) * frame_ms < self.audio.max_speech_ms:
                frame = self.recorder.read_frame()
                frames.append(frame)
                if self.vad.is_speech(frame):
                    silence_ms = 0
                else:
                    silence_ms += frame_ms
                if silence_ms >= self.audio.silence_timeout_ms:
                    break
        finally:
            self.recorder.stop()

        # 阶段三：拼成一整段音频送去识别
        speech = np.concatenate(frames) if frames else np.zeros(0, dtype=np.int16)
        text = self.asr.transcribe(speech)
        logger.info("识别结果：%s", text)
        return text

    def start_speaking(self) -> SpeechStream:
        """开一条新的语音输出流。之后用 feed() 喂文字，最后 await finish()。"""
        return SpeechStream(self.tts, self.player, self.audio.tts_chunk_min_chars)

    async def speak(self, text: str) -> None:
        """把一段现成的文字合成并播放完（文字不是流式到达时的简写）。"""
        stream = self.start_speaking()
        stream.feed(text)
        await stream.finish()

    async def run_forever(self, runtime) -> None:
        """语音模式主循环。runtime 是 AgentRuntime，负责"想"这一步。"""
        while True:
            user_text = await asyncio.to_thread(self.listen_once)
            if not user_text:
                continue
            speaker = self.start_speaking()
            async for piece in runtime.handle_input(user_text):   # 模型每出几个字就喂给语音流
                speaker.feed(piece)
            await speaker.finish()
