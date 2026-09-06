"""一段录音 -> 文字：两种监听器共用的收尾步骤。

  1. 太短不送识别
  2. 几乎无声不送识别：安静的音频会被识别模型"幻听"出字
  3. 识别
  4. 只有标点的结果当作没听清（环境音常被识别成一个孤零零的句号）
结果里带一句给屏幕看的人话说明，监听器直接打印即可。
"""

import logging
from dataclasses import dataclass

import numpy as np

from amiya.audio.asr import SpeechRecognizer
from amiya.config import AudioSettings

logger = logging.getLogger(__name__)


@dataclass
class Transcript:
    text: str        # 识别出的文字，被拒绝或没听清时为空
    seconds: float   # 录音时长
    peak: int        # 音量峰值（满量程 32768）
    note: str        # 给博士看的说明


def transcribe_frames(audio: AudioSettings, asr: SpeechRecognizer, frames: list[np.ndarray]) -> Transcript:
    seconds = len(frames) * audio.frame_ms / 1000
    if seconds * 1000 < audio.min_speech_ms:
        return Transcript("", seconds, 0, f"只录到 {seconds:.1f} 秒，忽略")
    samples = np.concatenate(frames)
    peak = int(np.abs(samples).max())
    if peak < audio.min_peak:
        return Transcript("", seconds, peak, f"录了 {seconds:.1f} 秒但几乎没有声音（峰值 {peak}，正常说话应有几千）。"
                                             f"请检查 configs/audio.yaml 的 input_device，python scripts/voice_check.py --list 可查编号")
    text = asr.transcribe(samples)
    if not text.strip("。，、？！?!,. \n"):
        text = ""
    logger.info("录音 %.1f 秒，峰值 %d，识别：%s", seconds, peak, text)
    return Transcript(text, seconds, peak, f"录了 {seconds:.1f} 秒（峰值 {peak}），识别：「{text or '（没听清）'}」")
