"""语音活动检测（VAD）：Silero VAD，通过 sherpa-onnx 运行，2 MB 的小模型，CPU 上每帧不到 1 毫秒。

输入：一帧音频（int16 数组，必须正好 512 个采样点，即 16 kHz 下 32 毫秒）
输出：这一帧里是否有人在说话

pipeline.py 用它判断"这句话说完了没有"（连续静音超过 silence_timeout_ms）和"唤醒后有没有立刻开口"。
静音多久算停顿由 pipeline 自己数帧，所以这里把模型内部的"最短静音"设得很小，让状态尽快翻转。
模型在第一次 is_speech() 时才加载。
"""

import logging
from pathlib import Path

import numpy as np

from amiya.config import AudioSettings

logger = logging.getLogger(__name__)


class VoiceActivityDetector:

    def __init__(self, audio: AudioSettings, models_dir: Path):
        self.audio = audio
        self.model_path = models_dir / audio.vad.model
        self._vad = None

    def _load(self) -> None:
        import sherpa_onnx

        if not self.model_path.is_file():
            raise FileNotFoundError(f"缺少 VAD 模型 {self.model_path}，请运行 python scripts/download_voice_models.py")
        config = sherpa_onnx.VadModelConfig()
        config.silero_vad.model = str(self.model_path)
        config.silero_vad.threshold = self.audio.vad.threshold
        config.silero_vad.min_silence_duration = 0.1
        config.silero_vad.min_speech_duration = 0.05    # 越小越早判出人声；句子开头靠 pre_roll 兜底
        config.silero_vad.window_size = self.audio.frame_samples
        config.sample_rate = self.audio.sample_rate
        self._vad = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=30)

    def is_speech(self, frame: np.ndarray) -> bool:
        """返回这一帧是否包含语音。"""
        if self._vad is None:
            self._load()
        self._vad.accept_waveform(frame.astype(np.float32) / 32768.0)
        return self._vad.is_speech_detected()

    def reset(self) -> None:
        """开始录一句新话之前清空状态。"""
        if self._vad is not None:
            self._vad.reset()
