"""语音活动检测（VAD）接口。

输入：一帧音频（int16 数组）
输出：这一帧里是否有人在说话

pipeline.py 用它判断"用户这句话说完了没有"：连续静音超过 silence_timeout_ms 就停止录音。
可以先用最简单的能量阈值实现，之后再换成 silero-vad 或自训练模型。
"""

import numpy as np

from amiya.config import AudioSettings


class VoiceActivityDetector:

    def __init__(self, audio: AudioSettings):
        self.audio = audio

    def is_speech(self, frame: np.ndarray) -> bool:
        """返回这一帧是否包含语音。"""
        raise NotImplementedError("TODO: 语音活动检测")
