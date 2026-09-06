"""本机播放 wav 文件。

用 sounddevice（跨平台，Windows / macOS / Linux 都走 PortAudio）播放，
wav 解析用标准库 wave，不依赖任何系统自带的播放命令。
play() 是阻塞的同步函数（播完才返回），调用方用 asyncio.to_thread 包一层。
"""

import wave
from pathlib import Path

import numpy as np
import sounddevice as sd


class AudioPlayer:

    def play(self, wav_path: Path) -> None:
        """播放一个 wav 文件，播完才返回。"""
        with wave.open(str(wav_path), "rb") as wav:
            sample_rate = wav.getframerate()
            channels = wav.getnchannels()
            raw = wav.readframes(wav.getnframes())

        # GSVI 输出的是 16 位 PCM；转成 (采样点数, 声道数) 的 int16 数组交给声卡
        samples = np.frombuffer(raw, dtype=np.int16).reshape(-1, channels)
        sd.play(samples, samplerate=sample_rate)
        sd.wait()
