"""不用麦克风的整链回放：让 GSVI 合成几句"博士的话"，当作麦克风输入喂给真实的唤醒词监听器（WakeWordListener.listen）。

用法（项目根目录，需要 GSVI 在跑、语音模型已下载）：python scripts/voice_replay.py
验证三种情况：一口气说"阿米娅，帮我查看邮箱"、只叫"阿米娅"然后停顿再说、没有唤醒词。
输出每种情况下流水线返回的文字、有没有播放"我在"应答、耗时。唤醒模型对合成语音的检出不是 100%，
偶尔一句没检出属正常，多跑一次即可；真人声音以 scripts/voice_check.py 为准。
"""

import asyncio
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from amiya.audio.asr import SpeechRecognizer            # noqa: E402
from amiya.audio.wake_listener import WakeWordListener  # noqa: E402
from amiya.audio.tts import GsviTtsClient               # noqa: E402
from amiya.audio.vad import VoiceActivityDetector       # noqa: E402
from amiya.audio.wake_word import WakeWordDetector      # noqa: E402
from amiya.config import load_settings                  # noqa: E402


class ReplayRecorder:
    """把一段音频按帧回放；放完后再给 max_extra 帧静音，超过就报错，免得没检出唤醒词时无限等待。"""

    def __init__(self, samples: np.ndarray, frame_samples: int, max_extra_frames: int = 400):
        self.frames = [samples[i:i + frame_samples] for i in range(0, len(samples) - frame_samples + 1, frame_samples)]
        self.frame_samples = frame_samples
        self.extra_left = max_extra_frames

    def start(self): pass
    def stop(self): pass
    def drain(self): pass

    def read_frame(self) -> np.ndarray:
        if self.frames:
            return self.frames.pop(0)
        self.extra_left -= 1
        if self.extra_left < 0:
            raise TimeoutError("音频放完后仍未结束（大概率是唤醒词没有被检出）")
        return np.zeros(self.frame_samples, dtype=np.int16)


class RecordingPlayer:
    def __init__(self):
        self.played = []

    def play(self, wav_path):
        self.played.append(Path(wav_path).name)


def load_16k(path: Path, sample_rate: int) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        rate, channels = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).reshape(-1, channels)[:, 0]
    step = rate // sample_rate
    try:
        from scipy.signal import resample_poly
        return resample_poly(x.astype(np.float32), 1, step).astype(np.int16)
    except ImportError:
        return np.convolve(x.astype(np.float32), np.ones(step) / step, mode="same")[::step].astype(np.int16)


async def main() -> None:
    settings = load_settings()
    audio = settings.audio
    models_dir = settings.project_root / audio.models_dir
    tts = GsviTtsClient(settings.tts, settings.project_root / "data" / "audio")
    silence = lambda seconds: np.zeros(int(seconds * audio.sample_rate), dtype=np.int16)   # noqa: E731
    try:
        async def say(text: str) -> np.ndarray:
            return load_16k(await tts.synthesize(text), audio.sample_rate)

        cases = {
            "一口气说": np.concatenate([silence(0.5), await say("阿米娅，帮我查看邮箱。"), silence(1.5)]),
            "先叫再停顿再说": np.concatenate([silence(0.5), await say("阿米娅。"), silence(1.2), await say("现在几点了？"), silence(1.5)]),
            "没有唤醒词": np.concatenate([silence(0.5), await say("今天天气怎么样？"), silence(1.5)]),
        }
        wake = WakeWordDetector(audio, models_dir)
        vad = VoiceActivityDetector(audio, models_dir)
        asr = SpeechRecognizer(audio, models_dir)
        for name, samples in cases.items():
            player = RecordingPlayer()
            listener = WakeWordListener(audio, ReplayRecorder(samples, audio.frame_samples), wake, vad, asr, player,
                                        ack_wav=Path("ack.wav"))
            started = time.perf_counter()
            try:
                text = listener.listen()
                outcome = f"返回「{text}」"
            except TimeoutError:
                outcome = "没有唤醒" + ("（对没有唤醒词的句子这是正确的）" if name == "没有唤醒词" else "（异常：唤醒词没被检出）")
            print(f"[{name}] 音频 {len(samples) / audio.sample_rate:.1f} 秒 -> {outcome}；"
                  f"应答播放 {player.played or '无'}；耗时 {time.perf_counter() - started:.1f} 秒", flush=True)
    finally:
        await tts.close()


if __name__ == "__main__":
    asyncio.run(main())
