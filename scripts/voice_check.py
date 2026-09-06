"""语音输入调参工具：用你自己的声音测试麦克风、唤醒、识别，并找出适合你声音的参数。不经过模型和 TTS。

用法（项目根目录）：
  python scripts/voice_check.py --list
      列出所有输入设备的编号。确认哪个才是你在用的麦克风，写进 configs/audio.yaml 的 input_device。

  python scripts/voice_check.py [--device 2] [--score 4 --threshold 0.15] [--seconds 30] [--save]
      实时监视：每 0.5 秒一行，显示音量条、VAD 有没有判为人声、唤醒有没有命中。
      说几次"阿米娅"，再说几句不含唤醒词的话。--score / --threshold 临时覆盖配置，方便试。
      --save 把这段录音存到 data/audio/mic_<时间>.wav，供下面的 --sweep 用。

  python scripts/voice_check.py --sweep data/audio/mic_xxx.wav
      对存下的录音做参数扫描：不同加分和阈值下各命中几次，一目了然地挑出适合你声音的组合，
      再写回 configs/audio.yaml 的 kws.score / kws.threshold。

  python scripts/voice_check.py --listen [--device 2]
      跑真实的 listen_once()：等唤醒、录到你说完、识别，打印她听到的文字，然后继续等下一次。
      这和正式运行只差"不回答"，用来确认整条链对你的声音是通的。Ctrl+C 退出。

  python scripts/voice_check.py --asr data/audio/mic_xxx.wav
      把一段录音整段识别一遍，再按 VAD 切句逐句识别。用来分辨"句子开头丢字"是谁的锅：
      整段识别里也没有开头 -> 麦克风驱动把声音开头吃掉了（关掉 Realtek 的噪声抑制 / 语音增强试试）；
      整段识别有、切句识别没有 -> 是切句的问题。

看什么：
  1. 说话时音量条不动 -> 设备选错了或被静音（先 --list，再 --device 换着试）
  2. 说话时没有"人声" -> vad.threshold 太高
  3. 说"阿米娅"时没有"★ 唤醒" -> --score 调高（4 -> 6 -> 8），或 --threshold 调低
  4. 不说"阿米娅"也命中 -> --score 调低或 --threshold 调高
"""

import argparse
import sys
import time
import wave
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import sounddevice as sd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from amiya.audio.asr import SpeechRecognizer            # noqa: E402
from amiya.audio.pipeline import VoicePipeline          # noqa: E402
from amiya.audio.recorder import Recorder               # noqa: E402
from amiya.audio.vad import VoiceActivityDetector       # noqa: E402
from amiya.audio.wake_word import WakeWordDetector      # noqa: E402
from amiya.config import load_settings                  # noqa: E402


class PrintingPlayer:
    """--listen 模式下不真的播"我在"，只打印。"""
    def play(self, wav_path):
        print("  （这里会播放应答语「我在」）", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="用你的声音测试语音输入")
    parser.add_argument("--list", action="store_true", help="列出输入设备")
    parser.add_argument("--device", type=int, default=None, help="输入设备编号")
    parser.add_argument("--score", type=float, default=None, help="临时覆盖 kws.score")
    parser.add_argument("--threshold", type=float, default=None, help="临时覆盖 kws.threshold")
    parser.add_argument("--seconds", type=int, default=30, help="监视多少秒")
    parser.add_argument("--save", action="store_true", help="监视结束后把录音存到 data/audio/")
    parser.add_argument("--sweep", type=str, default=None, help="对一个 wav 做参数扫描")
    parser.add_argument("--asr", type=str, default=None, help="把一个 wav 整段识别，再逐句识别")
    parser.add_argument("--listen", action="store_true", help="跑真实的 listen_once 循环")
    args = parser.parse_args()

    if args.list:
        default = sd.default.device[0]
        for i, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] > 0:
                print(f"  [{i}] {d['name']}{'   <- 当前默认' if i == default else ''}")
        return

    settings = load_settings()
    audio = settings.audio
    overrides = {}
    if args.device is not None:
        overrides["input_device"] = args.device
    if args.score is not None or args.threshold is not None:
        overrides["kws"] = audio.kws.model_copy(update={k: v for k, v in
                                                        [("score", args.score), ("threshold", args.threshold)] if v is not None})
    audio = audio.model_copy(update=overrides)
    models_dir = settings.project_root / audio.models_dir

    # ---------- 离线参数扫描 ----------
    if args.sweep:
        with wave.open(args.sweep, "rb") as w:
            assert w.getframerate() == audio.sample_rate, "请用本脚本 --save 存的 16 kHz 录音"
            samples = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        print(f"录音 {len(samples) / audio.sample_rate:.1f} 秒。各组合的唤醒命中次数（次数应等于你说「阿米娅」的次数，多了是误报，少了是漏检）：")
        print(f"{'score \\ thr':>12}" + "".join(f"{th:>8}" for th in [0.25, 0.15, 0.10, 0.05]))
        for score in [1.0, 2.0, 3.0, 4.0, 6.0, 8.0]:
            row = []
            for th in [0.25, 0.15, 0.10, 0.05]:
                detector = WakeWordDetector(audio.model_copy(update={"kws": audio.kws.model_copy(update={"score": score, "threshold": th})}), models_dir)
                hits = 0
                for start in range(0, len(samples) - audio.frame_samples + 1, audio.frame_samples):
                    if detector.detect(samples[start:start + audio.frame_samples]):
                        hits += 1
                row.append(hits)
            print(f"{score:>12}" + "".join(f"{h:>8}" for h in row))
        return

    # ---------- 整段识别 vs 切句识别 ----------
    if args.asr:
        with wave.open(args.asr, "rb") as w:
            assert w.getframerate() == audio.sample_rate, "请用本脚本 --save 存的 16 kHz 录音"
            samples = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        asr = SpeechRecognizer(audio, models_dir)
        vad = VoiceActivityDetector(audio, models_dir)
        print(f"录音 {len(samples) / audio.sample_rate:.1f} 秒")
        print(f"整段识别：「{asr.transcribe(samples)}」\n")
        print("按 VAD 切句（带 {} 毫秒预留）逐句识别：".format(audio.pre_roll_ms))
        recent: deque[np.ndarray] = deque(maxlen=max(1, audio.pre_roll_ms // audio.frame_ms))
        utterance: list[np.ndarray] = []
        silence_ms = 0
        for start in range(0, len(samples) - audio.frame_samples + 1, audio.frame_samples):
            frame = samples[start:start + audio.frame_samples]
            recent.append(frame)
            if vad.is_speech(frame):
                if not utterance:
                    utterance.extend(recent)
                    begin = start / audio.sample_rate
                else:
                    utterance.append(frame)
                silence_ms = 0
            elif utterance:
                utterance.append(frame)
                silence_ms += audio.frame_ms
                if silence_ms >= audio.silence_timeout_ms:
                    print(f"  第 {begin:5.1f} 秒起，{len(utterance) * audio.frame_ms / 1000:.1f} 秒：「{asr.transcribe(np.concatenate(utterance))}」")
                    utterance, silence_ms = [], 0
        if utterance:
            print(f"  第 {begin:5.1f} 秒起，{len(utterance) * audio.frame_ms / 1000:.1f} 秒：「{asr.transcribe(np.concatenate(utterance))}」")
        return

    device_name = sd.query_devices(audio.input_device if audio.input_device is not None else sd.default.device[0])["name"]
    print(f"设备：{device_name}")
    print(f"唤醒词 {audio.wake_words}，score {audio.kws.score}，threshold {audio.kws.threshold}")

    # ---------- 真实的 listen_once 循环 ----------
    if args.listen:
        pipeline = VoicePipeline(audio, Recorder(audio), WakeWordDetector(audio, models_dir), VoiceActivityDetector(audio, models_dir),
                                 SpeechRecognizer(audio, models_dir), tts=None, player=PrintingPlayer(), ack_wav=Path("ack"))
        print("说「阿米娅」唤醒，接着说一句话。她不会回答，只打印听到的内容。Ctrl+C 退出。\n", flush=True)
        while True:
            started = time.time()
            text = pipeline.listen_once()
            print(f"  听到：「{text}」   （唤醒到识别完成 {time.time() - started:.1f} 秒）\n", flush=True)

    # ---------- 实时监视 ----------
    print(f"监视 {args.seconds} 秒。请说几次「阿米娅」，再说几句别的。每 0.5 秒一行：音量 | 人声 | 唤醒；"
          f"每说完一句会打印识别结果\n", flush=True)
    recorder = Recorder(audio)
    vad = VoiceActivityDetector(audio, models_dir)
    wake = WakeWordDetector(audio, models_dir)
    asr = SpeechRecognizer(audio, models_dir)
    recorded: list[np.ndarray] = []
    recent: deque[np.ndarray] = deque(maxlen=max(1, audio.pre_roll_ms // audio.frame_ms))
    utterance: list[np.ndarray] = []
    recorder.start()
    started = last_print = time.time()
    peak, speech_frames, wake_hits, silence_ms = 0, 0, 0, 0
    try:
        while time.time() - started < args.seconds:
            frame = recorder.read_frame()
            recorded.append(frame)
            recent.append(frame)
            peak = max(peak, int(np.abs(frame).max()))
            is_speech = vad.is_speech(frame)
            speech_frames += is_speech
            if wake.detect(frame):
                wake_hits += 1
                print(f"  ★ 关键词模型唤醒！（第 {time.time() - started:.1f} 秒）", flush=True)
            # 和 pipeline 一样：用 VAD 切句，说完就识别，看她到底听到了什么。
            # VAD 判出人声有一两百毫秒的滞后，所以句子开头要带上之前 pre_roll_ms 的音频，否则开头会丢字
            if is_speech:
                if not utterance:
                    utterance.extend(recent)
                else:
                    utterance.append(frame)
                silence_ms = 0
            elif utterance:
                utterance.append(frame)
                silence_ms += audio.frame_ms
                if silence_ms >= audio.silence_timeout_ms:
                    if len(utterance) * audio.frame_ms >= audio.min_speech_ms + audio.silence_timeout_ms:
                        heard = asr.transcribe(np.concatenate(utterance))
                        print(f"  识别：「{heard}」", flush=True)
                    utterance, silence_ms = [], 0
            if time.time() - last_print >= 0.5:
                bar = "#" * min(40, peak // 400)
                print(f"  音量 {peak:5d} {bar:<40}| {'人声' if speech_frames else '    '}", flush=True)
                peak, speech_frames = 0, 0
                last_print = time.time()
    except KeyboardInterrupt:
        pass
    finally:
        recorder.stop()
    print(f"\n结束：关键词模型唤醒命中 {wake_hits} 次。正式运行时识别文字开头是「阿米娅」也算唤醒（稳路），不依赖关键词模型。")
    if args.save and recorded:
        path = ROOT / "data" / "audio" / f"mic_{datetime.now():%Y%m%d_%H%M%S}.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(audio.sample_rate)
            w.writeframes(np.concatenate(recorded).tobytes())
        print(f"录音已存到 {path.relative_to(ROOT)}，可以用 --sweep 对它做参数扫描。")


if __name__ == "__main__":
    main()
