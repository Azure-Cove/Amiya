"""语音识别（ASR）：SenseVoice，通过 sherpa-onnx 离线运行在 CPU 上。

输入：一整句话的音频（int16 数组，形状 (采样点数,)，采样率同 configs/audio.yaml）
输出：识别出的文字

SenseVoice 支持中英日韩粤，一句话在 CPU 上零点几秒。use_itn 开着时会把"二零二六年"规整成"2026年"。
模型在第一次 transcribe() 时才加载。这是同步函数，pipeline 会把它放到线程里跑。
"""

import logging
from pathlib import Path

import numpy as np

from amiya.config import AudioSettings

logger = logging.getLogger(__name__)


class SpeechRecognizer:

    def __init__(self, audio: AudioSettings, models_dir: Path):
        self.audio = audio
        self.model_dir = models_dir / audio.asr.dir
        self._recognizer = None

    def _load(self) -> None:
        import sherpa_onnx

        model = self.model_dir / self.audio.asr.model
        tokens = self.model_dir / "tokens.txt"
        if not model.is_file() or not tokens.is_file():
            raise FileNotFoundError(f"缺少识别模型 {model}，请运行 python scripts/download_voice_models.py")
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(model), tokens=str(tokens),
            num_threads=self.audio.asr.num_threads, sample_rate=self.audio.sample_rate,
            language=self.audio.asr.language, use_itn=self.audio.asr.use_itn,
        )

    def transcribe(self, audio: np.ndarray) -> str:
        """把一句话的音频转成文字。识别不出内容时返回空字符串。"""
        if self._recognizer is None:
            self._load()
        stream = self._recognizer.create_stream()
        stream.accept_waveform(self.audio.sample_rate, audio.astype(np.float32) / 32768.0)
        self._recognizer.decode_stream(stream)
        return stream.result.text.strip()
