"""语音识别（ASR）接口。

输入：一整句话的音频（int16 数组，形状 (采样点数,)，采样率同 configs/audio.yaml）
输出：识别出的文字

实现可以是本地模型（whisper / FunASR / 自训练），也可以是在线接口。
如果用在线接口，注意这个方法是同步的，pipeline 会把它放到线程里跑，
所以这里可以直接用 httpx.Client / requests 之类的同步请求。
"""

import numpy as np

from amiya.config import AudioSettings


class SpeechRecognizer:

    def __init__(self, audio: AudioSettings):
        self.audio = audio

    def transcribe(self, audio: np.ndarray) -> str:
        """把一句话的音频转成文字。识别不出内容时返回空字符串。"""
        raise NotImplementedError("TODO: 语音识别")
