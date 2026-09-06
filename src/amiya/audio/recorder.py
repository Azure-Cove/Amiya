"""麦克风录音接口。

约定（见 configs/audio.yaml 与 README）：
  - 采样率 sample_rate，单声道，16 位整数
  - read_frame() 每次返回一帧：numpy.ndarray，dtype=int16，形状 (frame_samples,)
  - 调用方保证 start() 与 stop() 成对出现

实现方案由你决定（sounddevice / pyaudio / 自己写），只要满足上面的约定，
pipeline.py 就能直接使用。
"""

import numpy as np

from amiya.config import AudioSettings


class Recorder:

    def __init__(self, audio: AudioSettings):
        self.audio = audio

    def start(self) -> None:
        """打开麦克风，开始持续采集。"""
        raise NotImplementedError("TODO: 打开音频输入流")

    def read_frame(self) -> np.ndarray:
        """阻塞直到采集满一帧，返回 int16 数组，长度为 self.audio.frame_samples。"""
        raise NotImplementedError("TODO: 从输入流读取一帧")

    def stop(self) -> None:
        """关闭麦克风。"""
        raise NotImplementedError("TODO: 关闭音频输入流")
