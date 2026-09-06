"""语音唤醒：sherpa-onnx 的流式关键词检测（KWS），不需要训练。

原理：一个预训练的中文流式语音模型，只负责在音频流里找"指定的几个词"。关键词用拼音单元定义，
所以"阿米娅"这种通用模型没见过的名字也能认。启动时把 wake_words 里的词用 text2token 转成拼音单元，
写成关键词文件交给模型。

输入：一帧音频（int16 数组）；输出：这一帧结束时是否检测到唤醒词。
模型在第一次 detect() 时才加载（命令行模式用不到，不必花时间）。
误唤醒多：调高 kws.threshold；唤不醒：调低 threshold 或调高 kws.score。

以后你自己训练的模型可以直接替换这个文件，接口不变。
"""

import hashlib
import logging
import re
from pathlib import Path

import numpy as np

from amiya.config import AudioSettings

logger = logging.getLogger(__name__)


def split_wake_word(text: str, words: list[str]) -> tuple[bool, str]:
    """识别结果开头是不是唤醒词（words 里含常见的误识别写法）；返回 (是否是, 去掉唤醒词和紧跟标点后的剩余文字)。"""
    ordered = sorted(words, key=len, reverse=True)          # 长的先匹配，"阿米娅"不会被"娅"抢先
    pattern = r"^[\s，,。.！!？?、]*(?:" + "|".join(re.escape(w) for w in ordered) + r")[\s，,。.！!？?、]*"
    match = re.match(pattern, text)
    if match is None:
        return False, text.strip()
    return True, text[match.end():].strip()


class WakeWordDetector:

    def __init__(self, audio: AudioSettings, models_dir: Path):
        self.audio = audio
        self.wake_words = audio.wake_words
        self.model_dir = models_dir / audio.kws.dir
        self._spotter = None
        self._stream = None

    def _load(self) -> None:
        import sherpa_onnx

        if not self.model_dir.is_dir():
            raise FileNotFoundError(f"缺少唤醒模型目录 {self.model_dir}，请运行 python scripts/download_voice_models.py")
        tokens = self.model_dir / "tokens.txt"
        encoder = next(p for p in sorted(self.model_dir.glob("encoder*.onnx")) if "int8" not in p.name)
        decoder = next(p for p in sorted(self.model_dir.glob("decoder*.onnx")) if "int8" not in p.name)
        joiner = next(p for p in sorted(self.model_dir.glob("joiner*.onnx")) if "int8" not in p.name)

        # 把"阿米娅"转成模型认识的拼音单元（ppinyin：声母和带声调的韵母分开），写成关键词文件，每行一个词
        token_lists = sherpa_onnx.text2token(self.wake_words, tokens=str(tokens), tokens_type="ppinyin")
        lines = [f"{' '.join(units)} @{word}" for units, word in zip(token_lists, self.wake_words)]
        keywords_file = self.model_dir / f"keywords_{hashlib.md5('|'.join(lines).encode()).hexdigest()[:8]}.txt"
        keywords_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        logger.info("唤醒词：%s", "; ".join(lines))

        self._spotter = sherpa_onnx.KeywordSpotter(
            tokens=str(tokens), encoder=str(encoder), decoder=str(decoder), joiner=str(joiner),
            keywords_file=str(keywords_file),
            keywords_threshold=self.audio.kws.threshold, keywords_score=self.audio.kws.score,
            num_threads=self.audio.kws.num_threads, sample_rate=self.audio.sample_rate,
        )
        self._stream = self._spotter.create_stream()

    def detect(self, frame: np.ndarray) -> bool:
        """喂入一帧，返回是否命中唤醒词。"""
        if self._spotter is None:
            self._load()
        self._stream.accept_waveform(self.audio.sample_rate, frame.astype(np.float32) / 32768.0)
        while self._spotter.is_ready(self._stream):
            self._spotter.decode_stream(self._stream)
        if self._spotter.get_result(self._stream):
            self._spotter.reset_stream(self._stream)
            return True
        return False

    def reset(self) -> None:
        """清空内部缓冲。每次唤醒成功后 pipeline 会调用一次。"""
        if self._stream is not None:
            self._spotter.reset_stream(self._stream)
