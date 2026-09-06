"""语音唤醒接口。

输入：一帧音频（int16 数组，见 recorder.py 的约定）
输出：这一帧结束时是否检测到唤醒词

实现可以是你自己训练的关键词模型，也可以是 openWakeWord 之类的现成方案。
如果模型需要跨帧累积上下文（通常都需要），把缓冲区放在实例属性里即可。
"""

import numpy as np

from amiya.config import AudioSettings


class WakeWordDetector:

    def __init__(self, audio: AudioSettings):
        self.audio = audio
        self.wake_words = audio.wake_words

    def detect(self, frame: np.ndarray) -> bool:
        """喂入一帧，返回是否命中唤醒词。"""
        raise NotImplementedError("TODO: 唤醒词检测")

    def reset(self) -> None:
        """清空内部缓冲。每次唤醒成功后 pipeline 会调用一次。"""
        raise NotImplementedError("TODO: 清空缓冲")
