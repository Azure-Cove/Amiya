"""按住说话：按住一个键开始录音，松开结束，整段送识别。语音模式的默认输入方式。

为什么是"按住 / 松开"而不是"按一下开始、再按一下结束"：终端里按住回车会连续产生很多次回车，
开始和结束瞬间成对触发，录到 0 秒（实测）。按下和松开是两个明确的事件，不会误触。

流程（listen）：
  1. 麦克风常开，等待按下。等待期间只保留最近 ptt_pre_roll_ms 的音频，其余丢掉（内存不涨）
  2. 按下：从保留的那一点音频开始攒，直到松开。手比嘴慢一点也不会丢字
  3. 松开：取出这段时间录到的全部帧
  4. 交给 utterance.transcribe_frames：检查时长和音量、识别、把说明打在屏幕上；开头习惯性的"阿米娅"去掉

按键监听用 pynput：它在自己的线程里收系统级的按键事件（终端没有焦点也能用），
KeyHold 只把"按下"和"松开"翻译成两个 threading.Event，按住时系统连续发的重复按下事件被去重。
"""

import logging
import threading

import numpy as np

from amiya.audio.asr import SpeechRecognizer
from amiya.audio.recorder import Recorder
from amiya.audio.utterance import transcribe_frames
from amiya.audio.wake_word import split_wake_word
from amiya.config import AudioSettings

logger = logging.getLogger(__name__)


class KeyHold:
    """跟踪某个键有没有被按住。key_name 可以是 pynput 的特殊键名（space、ctrl_r、f8…）或单个字符。"""

    def __init__(self, key_name: str):
        from pynput import keyboard          # 只在真的需要监听键盘时才导入

        self.key_name = key_name
        self._target = getattr(keyboard.Key, key_name, None) or keyboard.KeyCode.from_char(key_name)
        self._held = False
        self.pressed = threading.Event()
        self.released = threading.Event()
        self._listener = keyboard.Listener(on_press=self._on_press, on_release=self._on_release)
        self._listener.daemon = True
        self._listener.start()

    def _on_press(self, key) -> None:
        if key == self._target and not self._held:
            self._held = True
            self.released.clear()
            self.pressed.set()

    def _on_release(self, key) -> None:
        if key == self._target and self._held:
            self._held = False
            self.pressed.clear()
            self.released.set()

    def stop(self) -> None:
        self._listener.stop()


class PushToTalkListener:

    def __init__(self, audio: AudioSettings, recorder: Recorder, asr: SpeechRecognizer, key: KeyHold):
        self.audio = audio
        self.recorder = recorder
        self.asr = asr
        self.key = key
        # listen() 跑在线程里，主循环退出（Ctrl+C）时线程还在等按键；置上这个标记让它自己结束，
        # 否则解释器会一直等这个线程，程序卡住不退（实测）
        self._stopped = threading.Event()

    def banner(self) -> str:
        return (f"语音模式已就绪（按住说话）：按住 {self.key.key_name} 键说话，松开结束。Ctrl+C 退出。\n"
                f"麦克风：{self.recorder.device_name()}（在 configs/audio.yaml 的 input_device 里改）")

    def start(self) -> None:
        self.recorder.start()        # 麦克风常开：按下的瞬间就有声音，不用等声卡流启动

    def stop(self) -> None:
        self._stopped.set()
        self.recorder.stop()
        self.key.stop()

    def listen(self) -> str:
        """等博士按住键说完一句话，返回识别出的文字；没录到东西返回空串。程序退出时抛 EOFError 让线程结束。"""
        audio = self.audio
        keep = max(1, audio.ptt_pre_roll_ms // audio.frame_ms)

        print(f"按住 {self.key.key_name} 键说话 > ", end="", flush=True)
        tail: list[np.ndarray] = []
        while not self.key.pressed.wait(timeout=0.2):            # 等待期间只留最后一点音频
            if self._stopped.is_set():
                raise EOFError
            tail = (tail + self.recorder.read_all())[-keep:]
        frames = (tail + self.recorder.read_all())[-keep:]
        print("录音中……", end="", flush=True)
        while not self.key.released.wait(timeout=0.2):
            if self._stopped.is_set():
                raise EOFError
        frames += self.recorder.read_all()

        result = transcribe_frames(audio, self.asr, frames)
        print(result.note, flush=True)
        return split_wake_word(result.text, audio.wake_words + audio.wake_word_variants)[1]
