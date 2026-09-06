"""给 GSVI 测速：同一批句子，分别用"服务端默认参数"和"models.yaml 里的参数"各合成一遍，打印耗时对比。

用法（项目根目录）：python scripts/bench_tts.py
把 TTS 搬到另一台机器后，只改 models.yaml 的 base_url，再跑一次即可对比两台机器。

RTF = 合成耗时 / 音频时长。语音助手希望它在 0.3 以下；等于 1 表示合成一秒的语音要花一秒。
"""

import io
import time
import wave
from pathlib import Path
from urllib.parse import urlparse

import httpx
import yaml

ROOT = Path(__file__).resolve().parents[1]

SENTENCES = [
    "博士，早上好。",
    "博士，今天的天气不错，记得出门的时候带上外套，晚上可能会降温。",
    "博士，今天的天气不错，记得出门的时候带上外套，晚上可能会降温。另外，下午三点有一个会议，"
    "我已经帮您把资料整理好了，放在桌面的文件夹里。如果还有什么需要，随时告诉我。",
]


def main() -> None:
    tts = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text(encoding="utf-8"))["tts"]
    base_payload = {
        "version": tts["version"],
        "model_name": tts["model_name"],
        "prompt_text_lang": tts["prompt_text_lang"],
        "emotion": tts["default_emotion"],
        "text_lang": tts["text_lang"],
        "media_type": "wav",
    }
    # 两组对比：服务端默认（steps=16，并行开）；models.yaml 里配置的值
    variants = {
        "服务端默认": {},
        "models.yaml": {"parallel_infer": tts["parallel_infer"], "sample_steps": tts["sample_steps"]},
    }

    print(f"服务地址：{tts['base_url']}   模型：{tts['model_name']} ({tts['version']})\n")
    print(f"{'参数':<12}{'字数':>5}{'合成耗时':>10}{'音频时长':>10}{'RTF':>7}")
    with httpx.Client(base_url=tts["base_url"], timeout=600) as client:
        for label, extra in variants.items():
            for text in SENTENCES:
                t0 = time.perf_counter()
                r = client.post("/infer_single", json={**base_payload, "text": text, **extra})
                r.raise_for_status()
                elapsed = time.perf_counter() - t0

                audio = client.get(urlparse(r.json()["audio_url"]).path)
                with wave.open(io.BytesIO(audio.content)) as w:
                    duration = w.getnframes() / w.getframerate()
                print(f"{label:<12}{len(text):>5}{elapsed:>9.2f}s{duration:>9.2f}s{elapsed / duration:>7.2f}")
            print()


if __name__ == "__main__":
    main()
