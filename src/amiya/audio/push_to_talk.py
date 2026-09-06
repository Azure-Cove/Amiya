"""按住说话：按住一个键开始录音，松开结束，整段送识别。语音模式的默认输入方式。

为什么是"按住 / 松开"而不是"按一下开始、再按一下结束"：终端里按住回车会连续产生很多次回车，
开始和结束瞬间成对触发，录到 0 秒（实测）。按下和松开是两个明确的事件，不会误触。

流程（listen）：
  1. 麦克风常开，等待按下。等待期间只保留最近 ptt_pre_roll_ms 的音频，其余丢掉（内存不涨）
  2. 按下：从保留的那一点音频开始攒，直到松开。手比嘴慢一点也不会丢字
  3. 松开：取出这段时间录到的全部帧
  4. 先看时长和音量：太短或几乎无声就不送识别，安静的音频会被识别模型"幻听"出字
  5. 识别，把结果打在屏幕上，无论有没有内容；开头习惯性的"阿米娅"去掉

按键监听用 pynput：它在自己的线程里收系统级的按键事件（终端没有焦点也能用），
KeyHold 只把"按下"和"松开"翻译成两个 threading.Event，按住时系统连续发的重复按下事件被去重。
"""

import logging
import threading

import numpy as np

from amiya.audio.asr import SpeechRecognizer
from amiya.audio.recorder import Recorder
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

    def wait_release(self) -> None:
        self.released.wait()

    def stop(self) -> None:
        self._listener.stop()


class PushToTalkListener:

    def __init__(self, audio: AudioSettings, recorder: Recorder, asr: SpeechRecognizer, key: KeyHold):
        self.audio = audio
        self.recorder = recorder
        self.asr = asr
        self.key = key

    def banner(self) -> str:
        return (f"语音模式已就绪（按住说话）：按住 {self.key.key_name} 键说话，松开结束。Ctrl+C 退出。\n"
                f"麦克风：{self.recorder.device_name()}（在 configs/audio.yaml 的 input_device 里改）")

    def start(self) -> None:
        self.recorder.start()        # 麦克风常开：按下的瞬间就有声音，不用等声卡流启动

    def stop(self) -> None:
        self.recorder.stop()
        self.key.stop()

    def listen(self) -> str:
        """等博士按住键说完一句话，返回识别出的文字；没录到东西返回空串。"""
        audio = self.audio
        keep = max(1, audio.ptt_pre_roll_ms // audio.frame_ms)

        print(f"按住 {self.key.key_name} 键说话 > ", end="", flush=True)
        tail: list[np.ndarray] = []
        while not self.key.pressed.wait(timeout=0.2):            # 等待期间只留最后一点音频
            tail = (tail + self.recorder.read_all())[-keep:]
        frames = (tail + self.recorder.read_all())[-keep:]
        print("录音中……", end="", flush=True)
        self.key.wait_release()
        frames += self.recorder.read_all()

        seconds = len(frames) * audio.frame_ms / 1000
        if seconds * 1000 < audio.min_speech_ms:
            print(f"只录到 {seconds:.1f} 秒，忽略", flush=True)
            return ""
        samples = np.concatenate(frames)
        peak = int(np.abs(samples).max())
        if peak < audio.min_peak:
            print(f"录了 {seconds:.1f} 秒但几乎没有声音（峰值 {peak}，正常说话应有几千）。"
                  f"请检查 configs/audio.yaml 的 input_device，python scripts/voice_check.py --list 可查编号", flush=True)
            return ""
        text = self.asr.transcribe(samples)
        if not text.strip("。，、？！?!,. \n"):                    # 环境音会被识别成一个孤零零的句号
            text = ""
        print(f"录了 {seconds:.1f} 秒（峰值 {peak}），识别：「{text or '（没听清）'}」", flush=True)
        logger.info("按住说话 %.1f 秒，峰值 %d，识别：%s", seconds, peak, text)
        return split_wake_word(text, audio.wake_words + audio.wake_word_variants)[1]
