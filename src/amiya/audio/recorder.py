"""麦克风录音：用 sounddevice 打开输入流，声卡每采满一帧就通过回调放进队列，read_frame() 从队列里取。

约定（见 configs/audio.yaml 与 README）：
  - 采样率 sample_rate，单声道，16 位整数
  - read_frame() 每次返回一帧：numpy.ndarray，dtype=int16，形状 (frame_samples,)
  - start() 与 stop() 成对出现；drain() 丢掉队列里积压的帧（播放应答音期间录到的回声不要）

为什么用回调加队列而不是直接 stream.read()：回调在声卡线程里跑，永远不会漏帧；
主线程慢了帧也只是在队列里排队，不会丢。
"""

import logging
import queue

import numpy as np
import sounddevice as sd

from amiya.config import AudioSettings

logger = logging.getLogger(__name__)


class Recorder:

    def __init__(self, audio: AudioSettings):
        self.audio = audio
        self._queue: queue.Queue[np.ndarray] = queue.Queue()
        self._stream: sd.InputStream | None = None

    def device_name(self) -> str:
        """当前会用的输入设备名字，给启动提示用。"""
        try:
            device = self.audio.input_device if self.audio.input_device is not None else sd.default.device[0]
            return f"[{device}] {sd.query_devices(device)['name']}"
        except Exception as e:      # 设备编号写错等，不影响启动，让提示里看得见
            return f"无法识别的设备 {self.audio.input_device!r}（{e}）"

    def start(self) -> None:
        """打开麦克风，开始持续采集。"""
        def on_audio(indata, frames, time_info, status):
            if status:
                logger.warning("录音状态：%s", status)
            self._queue.put(indata[:, 0].copy())        # 单声道：取第 0 列；copy 是因为 indata 会被声卡复用

        self._stream = sd.InputStream(
            samplerate=self.audio.sample_rate,
            channels=self.audio.channels,
            dtype="int16",
            blocksize=self.audio.frame_samples,         # 每次回调正好一帧
            device=self.audio.input_device,
            callback=on_audio,
        )
        self._stream.start()

    def read_frame(self) -> np.ndarray:
        """阻塞直到拿到一帧，返回 int16 数组，长度为 self.audio.frame_samples。"""
        return self._queue.get()

    def read_all(self) -> list[np.ndarray]:
        """把队列里积压的帧一次全部取出（按键说话模式：按下结束键时，这段时间录到的全在这里）。"""
        frames = []
        while True:
            try:
                frames.append(self._queue.get_nowait())
            except queue.Empty:
                return frames

    def drain(self) -> None:
        """丢掉队列里积压的所有帧。"""
        self.read_all()

    def stop(self) -> None:
        """关闭麦克风。"""
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        self.drain()
