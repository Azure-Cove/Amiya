"""完整语音交互流水线：拿到博士的一句话 -> 识别 -> 交给 Agent -> 合成 -> 播放。

这个文件把四个输入组件（录音、唤醒、VAD、ASR）和语音输出流（speech_stream.py）串起来。
组件之间只通过 int16 音频帧和字符串交流，互不依赖。

"拿到博士的一句话"有两种方式，由 configs/audio.yaml 的 listen_mode 决定：
  key   listen_by_key()：按回车开始录音，说完再按回车结束，整段送识别。不依赖唤醒模型和 VAD。
  wake  listen_once()：待机听唤醒词，再录到说完。关键词模型对真人声音实测不可靠，接口保留，默认不用。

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
from typing import Callable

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
        read_key: Callable[[str], str] = input,   # 按键说话模式里"等一次回车"的函数，测试时换成假的
    ):
        self.audio = audio
        self.recorder = recorder
        self.wake_word = wake_word
        self.vad = vad
        self.asr = asr
        self.tts = tts
        self.player = player
        self.ack_wav = ack_wav
        self.read_key = read_key

    # ---------- 语音输入：按键说话 ----------

    def listen_by_key(self) -> str:
        """按回车开始录音，说完再按回车结束，整段送识别。返回去掉开头唤醒词后的文字；没录到东西返回空串。

        步骤：
          1. 先打开麦克风再等回车：声卡流启动要几百毫秒，放在等待期间完成，不会吃掉开头的话
          2. 按下"开始"：把之前积压的音频丢掉，从这一刻起算
          3. 按下"结束"：一次取出这段时间录到的全部帧（录音期间主线程在等回车，声卡回调一直在往队列里放）
          4. 先看时长和音量：太短或几乎无声就不送识别，安静的音频会被识别模型"幻听"出字
          5. 识别，把结果打在屏幕上，无论有没有内容
        不用 VAD，不用唤醒模型。
        """
        audio = self.audio
        self.recorder.start()
        try:
            self.read_key("按回车开始说话 > ")
            self.recorder.drain()
            print("录音中……说完按回车结束", flush=True)
            self.read_key("")
            frames = self.recorder.read_all()
        finally:
            self.recorder.stop()

        seconds = len(frames) * audio.frame_ms / 1000
        if seconds * 1000 < audio.min_speech_ms:
            print(f"  只录到 {seconds:.1f} 秒，忽略", flush=True)
            return ""
        samples = np.concatenate(frames)
        peak = int(np.abs(samples).max())
        if peak < audio.min_peak:
            print(f"  录了 {seconds:.1f} 秒但几乎没有声音（峰值 {peak}，正常说话应有几千）。"
                  f"请检查 configs/audio.yaml 的 input_device，python scripts/voice_check.py --list 可查编号", flush=True)
            return ""
        text = self.asr.transcribe(samples)
        if not text.strip("。，、？！?!,. \n"):          # 环境音会被识别成一个孤零零的句号，当作没听到
            text = ""
        print(f"  录了 {seconds:.1f} 秒（峰值 {peak}），识别：「{text or '（没听清）'}」", flush=True)
        logger.info("按键录音 %.1f 秒，峰值 %d，识别：%s", seconds, peak, text)
        return self._split_wake_word(text)[1]

    # ---------- 语音输入：唤醒词 ----------

    def listen_once(self) -> str:
        """待机直到听到唤醒词，接着拿到博士的那句话，返回去掉唤醒词后的文字；没人说话返回空串。

        待机时两条路并行：
          快路：每帧喂给关键词模型，命中就立刻进入录音（不用等博士说完）
          稳路：用 VAD 切出博士说的每句话，说完后交给识别，识别文字开头是唤醒词就算唤醒；
                这时后面的命令已经识别出来了，直接用；如果只叫了名字，就应一句再等命令
        """
        audio = self.audio
        frame_ms = audio.frame_ms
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
                    return self._split_wake_word(text)[1]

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
                        # 一句话说完了：看开头是不是唤醒词
                        if speech_ms >= audio.min_speech_ms:
                            heard = self.asr.transcribe(np.concatenate(utterance))
                            woke, command = self._split_wake_word(heard)
                            logger.info("待机识别：「%s」%s", heard, " -> 唤醒" if woke else "")
                            if woke:
                                self.wake_word.reset()
                                if command:
                                    return command                     # 一口气把命令也说了
                                text = self._record_utterance([], allow_ack=True, wait_ms=audio.ack_wait_ms)
                                return self._split_wake_word(text)[1]  # 只叫了名字：应答后等命令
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
        text = self.asr.transcribe(np.concatenate(frames))
        logger.info("识别结果：%s", text)
        return text

    def _split_wake_word(self, text: str) -> tuple[bool, str]:
        """识别结果开头是不是唤醒词（含常见的误识别写法）；返回 (是否是, 去掉唤醒词和紧跟标点后的剩余文字)。"""
        words = sorted(self.audio.wake_words + self.audio.wake_word_variants, key=len, reverse=True)
        pattern = r"^[\s，,。.！!？?、]*(?:" + "|".join(re.escape(w) for w in words) + r")[\s，,。.！!？?、]*"
        match = re.match(pattern, text)
        if match is None:
            return False, text.strip()
        return True, text[match.end():].strip()

    def _strip_wake_word(self, text: str) -> str:
        return self._split_wake_word(text)[1]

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
        if self.audio.listen_mode == "key":
            listen = self.listen_by_key
            banner = "语音模式已就绪（按键说话）：按回车开始录音，说完再按回车。Ctrl+C 退出。"
        else:
            listen = self.listen_once
            banner = f"语音模式已就绪（唤醒词）：说「{'」或「'.join(self.audio.wake_words)}」唤醒我。Ctrl+C 退出。"
        device = getattr(self.recorder, "device_name", lambda: "未知")()
        logger.info("%s 麦克风：%s", banner, device)
        print(f"{banner}\n麦克风：{device}（在 configs/audio.yaml 的 input_device 里改）")   # INFO 日志不上屏，这些必须让博士看见
        while True:
            try:
                user_text = await asyncio.to_thread(listen)
            except EOFError:            # 标准输入关了（按键模式下再也等不到回车），正常退出
                break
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
