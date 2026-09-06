"""语音输出流水线：文字陆续到达 -> 按标点切段 -> 逐段合成 -> 按顺序播放。三步同时进行。

用法：
    stream = SpeechStream(tts, player, min_chars)
    stream.feed("博士，")          # 文字来一点喂一点（模型流式输出时每次只有几个字）
    stream.feed("今天天气不错。")
    await stream.finish()          # 把剩余文字合成完、全部播完才返回

内部结构（两个后台任务 + 两个队列）：
    feed() ──切出整段──▶ _texts 队列 ──▶ _synth_loop 合成 ──▶ _wavs 队列 ──▶ _play_loop 播放
合成任务一次只处理一段（实测 GSVI 服务端是串行的，同时发多个请求只会让第一段更晚完成），
但它不必等播放：播放第 N 段时，第 N+1 段已经在合成，第 N+2 段的文字可能还在生成。
"""

import asyncio
import logging
from pathlib import Path

from amiya.audio.player import AudioPlayer
from amiya.audio.tts import GsviTtsClient

logger = logging.getLogger(__name__)

# 遇到这些标点就切一段（中英文的逗号、句号、问号、感叹号、分号、省略号）；换行也算
SPEECH_SEPARATORS = "，。！？；…,.!?;"


class SpeechStream:

    def __init__(self, tts: GsviTtsClient, player: AudioPlayer, min_chars: int):
        self.tts = tts
        self.player = player
        self.min_chars = min_chars
        self._buffer = ""                                       # 还没凑成一段的文字
        self._texts: asyncio.Queue[str | None] = asyncio.Queue()    # 待合成的段；None 表示没有更多了
        self._wavs: asyncio.Queue[Path | None] = asyncio.Queue()    # 已合成待播放的文件；None 表示结束
        self._synth_worker = asyncio.create_task(self._synth_loop())
        self._play_worker = asyncio.create_task(self._play_loop())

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
        """文字已经全部喂完：把零头也送去合成，然后等全部播完。合成出错会在这里抛出。"""
        rest = self._buffer.strip()
        if rest:
            self._texts.put_nowait(rest)
        self._buffer = ""
        self._texts.put_nowait(None)
        await self._play_worker
        await self._synth_worker

    async def _synth_loop(self) -> None:
        """后台任务：从 _texts 取一段，合成，放进 _wavs。一次只合成一段。"""
        try:
            while True:
                text = await self._texts.get()
                if text is None:
                    return
                logger.debug("合成：%s", text)
                self._wavs.put_nowait(await self.tts.synthesize(text))
        finally:
            self._wavs.put_nowait(None)     # 无论正常结束还是出错，都通知播放任务收尾

    async def _play_loop(self) -> None:
        """后台任务：从 _wavs 按顺序取文件播放。播放是阻塞的，放到线程里。"""
        while True:
            wav_path = await self._wavs.get()
            if wav_path is None:
                return
            await asyncio.to_thread(self.player.play, wav_path)
