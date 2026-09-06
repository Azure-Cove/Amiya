"""语音交互主循环与语音输出：拿到博士的一句话 -> 交给 Agent -> 边生成边合成播放。

"拿到博士的一句话"由一个监听器负责，主循环只调用它的 listen()。有两种监听器，由 configs/audio.yaml 的 listen_mode 决定：
  key   push_to_talk.py 的 PushToTalkListener：按住键说话，松开结束。默认。
  wake  wake_listener.py 的 WakeWordListener：待机听"阿米娅"。接口保留，默认不用。
监听器都是同步的（一直在读麦克风、等按键），主循环用 asyncio.to_thread 把它放到线程里等。
语音输出走 speech_stream.py：模型生成、语音合成、播放三步同时进行。
"""

import asyncio
import logging
from typing import Protocol

from amiya.audio.player import AudioPlayer
from amiya.audio.speech_stream import SpeechStream
from amiya.audio.tts import GsviTtsClient
from amiya.config import AudioSettings

logger = logging.getLogger(__name__)


class Listener(Protocol):
    """两种监听器共同的样子。"""
    def banner(self) -> str: ...
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def listen(self) -> str: ...


class VoicePipeline:

    def __init__(self, audio: AudioSettings, tts: GsviTtsClient, player: AudioPlayer):
        self.audio = audio
        self.tts = tts
        self.player = player
        self.speaking = asyncio.Lock()   # 同一时刻只能有一段话在说：回答博士和主动开口不能撞在一起

    def start_speaking(self) -> SpeechStream:
        """开一条新的语音输出流。之后用 feed() 喂文字，最后 await finish()。"""
        return SpeechStream(self.tts, self.player, self.audio.tts_chunk_min_chars)

    async def speak(self, text: str) -> None:
        """把一段现成的文字合成并播放完（文字不是流式到达时的简写）。"""
        async with self.speaking:
            stream = self.start_speaking()
            stream.feed(text)
            await stream.finish()

    async def run_forever(self, runtime, listener: Listener) -> None:
        """语音模式主循环。runtime 是 AgentRuntime，负责"想"这一步。"""
        listener.start()
        banner = listener.banner()
        logger.info(banner.replace("\n", " "))
        print(banner)       # INFO 日志不上屏，这些必须让博士看见
        try:
            while True:
                try:
                    user_text = await asyncio.to_thread(listener.listen)
                except EOFError:            # 标准输入关了，正常退出
                    break
                if not user_text:
                    continue
                print(f"博士> {user_text}")
                print("阿米娅> ", end="", flush=True)
                async with self.speaking:
                    speaker = self.start_speaking()
                    async for piece in runtime.handle_input(user_text):   # 模型每出几个字就喂给语音流
                        print(piece, end="", flush=True)
                        speaker.feed(piece)
                    print()
                    await speaker.finish()
        finally:
            listener.stop()
