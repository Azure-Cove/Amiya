"""语音输出流水线：文字陆续到达 -> 按标点切段 -> 逐段合成 -> 按顺序交给 sink。三步同时进行。

用法：
    stream = SpeechStream(tts, sink, min_chars)
    stream.feed("博士，")          # 文字来一点喂一点（模型流式输出时每次只有几个字）
    stream.feed("今天天气不错。")
    await stream.finish()          # 把剩余文字合成完、全部交付完才返回

sink 是 async def sink(wav_path, text)，决定合成好的一段去哪：
    local_sink(player)   本机播放（放到线程里，播完才返回）
    Client.audio_sink    API 模式：把文件 URL 推给远端客户端（api/hub.py）
    merge_sinks(...)     几个一起：主动开口时本机播、也推给所有客户端

内部结构（两个后台任务 + 两个队列）：
    feed() ──切出整段──▶ _texts 队列 ──▶ _synth_loop 合成 ──▶ _wavs 队列 ──▶ _deliver_loop 交给 sink
合成任务一次只处理一段（实测 GSVI 服务端是串行的，同时发多个请求只会让第一段更晚完成），
但它不必等播放：播放第 N 段时，第 N+1 段已经在合成，第 N+2 段的文字可能还在生成。
"""

import asyncio
import logging
from pathlib import Path
from typing import Awaitable, Callable

from amiya.audio.player import AudioPlayer
from amiya.audio.tts import GsviTtsClient

logger = logging.getLogger(__name__)

# 遇到这些标点就切一段（中英文的逗号、句号、问号、感叹号、分号、省略号）；换行也算
SPEECH_SEPARATORS = "，。！？；…,.!?;"

Sink = Callable[[Path, str], Awaitable[None]]


def local_sink(player: AudioPlayer) -> Sink:
    """本机播放。播放是阻塞的，放到线程里。"""
    async def play(wav_path: Path, text: str) -> None:
        await asyncio.to_thread(player.play, wav_path)
    return play


def merge_sinks(*sinks: Sink) -> Sink:
    """把一段音频依次交给几个 sink（先推给远端再本机播放，远端不用等本机播完）。"""
    async def deliver(wav_path: Path, text: str) -> None:
        for sink in sinks:
            await sink(wav_path, text)
    return deliver


class SpeechStream:

    def __init__(self, tts: GsviTtsClient, sink: Sink, min_chars: int):
        self.tts = tts
        self.sink = sink
        self.min_chars = min_chars
        self._buffer = ""                                       # 还没凑成一段的文字
        self._texts: asyncio.Queue[str | None] = asyncio.Queue()                  # 待合成的段；None 表示没有更多了
        self._wavs: asyncio.Queue[tuple[Path, str] | None] = asyncio.Queue()      # 已合成待交付的 (文件, 文字)；None 表示结束
        self._synth_worker = asyncio.create_task(self._synth_loop())
        self._deliver_worker = asyncio.create_task(self._deliver_loop())

    def feed(self, piece: str) -> None:
        """喂入一小段文字。攒够 min_chars 个字并遇到标点，就切成一段送去合成。"""
        for ch in piece:
            if ch == "\n":
                if len(self._buffer.strip()) >= self.min_chars:
                    self._texts.put_nowait(self._buffer.strip())
                    self._buffer = ""
                continue
            if not self._buffer and ch in SPEECH_SEPARATORS:
                continue            # 上一段刚切完，紧跟着的标点（如"……"的后半个）没有意义，丢掉
            self._buffer += ch
            if ch in SPEECH_SEPARATORS and len(self._buffer.strip()) >= self.min_chars:
                self._texts.put_nowait(self._buffer.strip())
                self._buffer = ""

    async def finish(self) -> None:
        """文字已经全部喂完：把零头也送去合成，然后等全部交付完。合成出错会在这里抛出。"""
        rest = self._buffer.strip()
        if rest:
            self._texts.put_nowait(rest)
        self._buffer = ""
        self._texts.put_nowait(None)
        await self._deliver_worker
        await self._synth_worker

    async def _synth_loop(self) -> None:
        """后台任务：从 _texts 取一段，合成，放进 _wavs。一次只合成一段。"""
        try:
            while True:
                text = await self._texts.get()
                if text is None:
                    return
                logger.debug("合成：%s", text)
                self._wavs.put_nowait((await self.tts.synthesize(text), text))
        finally:
            self._wavs.put_nowait(None)     # 无论正常结束还是出错，都通知交付任务收尾

    async def _deliver_loop(self) -> None:
        """后台任务：从 _wavs 按顺序取出，交给 sink。"""
        while True:
            item = await self._wavs.get()
            if item is None:
                return
            wav_path, text = item
            await self.sink(wav_path, text)
