"""wav 文件读写。项目里所有"把 wav 变成 16 kHz 单声道 int16 数组"的地方都用这里，不再各处各写一份。

降采样必须先低通再抽点：直接每 3 个点取 1 个会产生混叠，唤醒模型就认不出（实测）。
有 scipy 用它，没有就用简单的滑动平均做低通。
"""

import wave
from pathlib import Path

import numpy as np


def read_wav(path: Path | str, target_rate: int) -> np.ndarray:
    """读 16 位 PCM 的 wav，取第一个声道，重采样到 target_rate，返回 int16 数组。"""
    with wave.open(str(path), "rb") as w:
        rate, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError(f"只支持 16 位 PCM 的 wav：{path}")
    samples = np.frombuffer(raw, dtype=np.int16).reshape(-1, channels)[:, 0]
    if rate == target_rate:
        return samples.copy()
    if rate % target_rate:
        raise ValueError(f"采样率 {rate} 不是 {target_rate} 的整数倍，无法简单降采样：{path}")
    step = rate // target_rate
    try:
        from scipy.signal import resample_poly
        return resample_poly(samples.astype(np.float32), 1, step).astype(np.int16)
    except ImportError:
        smoothed = np.convolve(samples.astype(np.float32), np.ones(step) / step, mode="same")
        return smoothed[::step].astype(np.int16)


def write_wav(path: Path | str, samples: np.ndarray, rate: int) -> None:
    """把单声道 int16 数组写成 wav。"""
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.asarray(samples, dtype=np.int16).tobytes())
