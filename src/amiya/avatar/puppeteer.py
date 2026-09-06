"""操偶：把"当前情绪 + 当前口型"持续发给 VTube Studio。项目里第五处并发（main.py 用 create_task 启动 run_forever）。

为什么要持续发：注入的参数值大约一秒就失效，模型会退回默认脸。所以这里每秒发 fps 次，
每次都是完整的一张脸：情绪预设的参数（configs/avatar.yaml）、说话时的嘴巴开度、待机时的轻微摆头。

切换要平滑：换情绪时目标值一下子变了，但发出去的值不能跳，每帧只朝目标走一段。
用的是最简单的"指数逼近"：当前值 += (目标 - 当前) × (1 - e^(-dt/τ))，τ 是 transition_seconds，
意思是大约 τ 秒走完三分之二的路、3τ 秒基本到位。嘴巴用更短的 τ（mouth_smoothing_seconds），
不然口型跟不上音节。

口型：lipsync(wav) 先算好整段音频每 1/fps 秒的音量（均方根，按峰值归一化再乘 mouth_gain），
记下开始时刻；发送循环根据"现在过了多久"取对应那一格的值。播放和口型各走各的时间轴，靠开始时刻对齐。
"""

import asyncio
import logging
import math
import wave
from pathlib import Path

import numpy as np

from amiya.audio.player import AudioPlayer
from amiya.audio.speech_stream import Sink
from amiya.avatar.vtube import VTubeStudio
from amiya.config import AvatarSettings

logger = logging.getLogger(__name__)


class Puppeteer:

    def __init__(self, vts: VTubeStudio, settings: AvatarSettings):
        self.vts = vts
        self.settings = settings
        self.emotion = settings.default_emotion
        self._current: dict[str, float] = {}      # 上一帧真正发出去的脸，每帧朝目标逼近
        self._mouth_levels: list[float] = []      # 正在说的这段音频每一格的嘴巴开度
        self._mouth_started = 0.0                 # 这段音频开始的时刻（事件循环时间）

    def set_emotion(self, name: str) -> None:
        if name not in self.settings.emotions:
            logger.warning("没有叫 %s 的情绪预设，可用：%s", name, "、".join(self.settings.emotions))
            return
        self.emotion = name

    def target(self, now: float) -> dict[str, float]:
        """此刻这张脸该长什么样：默认情绪打底，叠上当前情绪，再叠嘴巴和摆头。"""
        params = dict(self.settings.emotions.get(self.settings.default_emotion, {}))
        params.update(self.settings.emotions.get(self.emotion, {}))
        params["MouthOpen"] = max(params.get("MouthOpen", 0.0), self.mouth_at(now))
        if self.settings.vtube.idle_sway:
            params["FaceAngleX"] = params.get("FaceAngleX", 0.0) + 3.0 * math.sin(now / 2.3)
            params["FaceAngleY"] = params.get("FaceAngleY", 0.0) + 2.0 * math.sin(now / 3.1)
        return params

    def face(self, now: float, dt: float = math.inf) -> dict[str, float]:
        """这一帧发出去的脸：从上一帧朝目标逼近 dt 秒的量。dt 不给就直接到位。"""
        vtube = self.settings.vtube
        for name, goal in self.target(now).items():
            tau = vtube.mouth_smoothing_seconds if name == "MouthOpen" else vtube.transition_seconds
            step = 1.0 if tau <= 0 or dt == math.inf else 1 - math.exp(-dt / tau)
            current = self._current.get(name, goal)
            self._current[name] = current + (goal - current) * step
        return dict(self._current)

    def mouth_at(self, now: float) -> float:
        if not self._mouth_levels:
            return 0.0
        index = int((now - self._mouth_started) * self.settings.vtube.fps)
        if index < 0 or index >= len(self._mouth_levels):
            return 0.0
        return self._mouth_levels[index]

    async def lipsync(self, wav_path: Path) -> None:
        """在播放这段 wav 的同时调用：算好音量包络，让发送循环按时间取值；等到这段说完才返回。"""
        with wave.open(str(wav_path), "rb") as w:
            rate, channels = w.getframerate(), w.getnchannels()
            samples = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).reshape(-1, channels)[:, 0].astype(np.float32)
        window = max(rate // self.settings.vtube.fps, 1)
        loudness = [float(np.sqrt(np.mean(samples[i:i + window] ** 2))) for i in range(0, len(samples), window)]
        peak = max(loudness) or 1.0
        self._mouth_levels = [min(value / peak * self.settings.vtube.mouth_gain, 1.0) for value in loudness]
        self._mouth_started = asyncio.get_running_loop().time()
        await asyncio.sleep(len(samples) / rate)
        self._mouth_levels = []

    def speaking_sink(self, player: AudioPlayer) -> Sink:
        """给语音流用的 sink：本机播放一段音频的同时驱动口型，两者同时开始。"""
        async def deliver(wav_path: Path, text: str) -> None:
            await asyncio.gather(asyncio.to_thread(player.play, wav_path), self.lipsync(wav_path))
        return deliver

    async def run_forever(self) -> None:
        interval = 1 / self.settings.vtube.fps
        last = asyncio.get_running_loop().time()
        while True:
            now = asyncio.get_running_loop().time()
            try:
                await self.vts.set_parameters(self.face(now, now - last))
            except Exception as e:
                logger.warning("VTube Studio 断开了（%s），形象停止驱动", e)
                return
            last = now
            await asyncio.sleep(interval)
