"""下载语音输入需要的三个 sherpa-onnx 模型到 configs/audio.yaml 里的 models_dir（默认 data/models/）。

用法（项目根目录）：
    python scripts/download_voice_models.py            全部下载（唤醒 33 MB、VAD 0.6 MB、识别约 1 GB）
    python scripts/download_voice_models.py kws vad    只下载指定的几个
已经存在的不会重复下载；压缩包解开后会删掉。下载中断了重跑即可（会重新下载那一个）。
"""

import sys
import tarfile
from pathlib import Path

import httpx
import yaml

ROOT = Path(__file__).resolve().parents[1]
RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download"


def main() -> None:
    audio = yaml.safe_load((ROOT / "configs" / "audio.yaml").read_text(encoding="utf-8"))
    models_dir = ROOT / audio["models_dir"]
    models_dir.mkdir(parents=True, exist_ok=True)

    # 名字 -> (下载地址, 解开后应该存在的路径)
    targets = {
        "kws": (f"{RELEASES}/kws-models/{audio['kws']['dir']}.tar.bz2", models_dir / audio["kws"]["dir"]),
        "vad": (f"{RELEASES}/asr-models/{audio['vad']['model']}", models_dir / audio["vad"]["model"]),
        "asr": (f"{RELEASES}/asr-models/{audio['asr']['dir']}.tar.bz2", models_dir / audio["asr"]["dir"]),
    }
    wanted = sys.argv[1:] or list(targets)

    for name in wanted:
        url, expected = targets[name]
        if expected.exists():
            print(f"[{name}] 已存在：{expected.relative_to(ROOT)}")
            continue
        archive = models_dir / url.rsplit("/", 1)[-1]
        print(f"[{name}] 下载 {url}")
        with httpx.stream("GET", url, follow_redirects=True, timeout=60) as response:
            response.raise_for_status()
            total = int(response.headers.get("content-length", 0))
            done = 0
            with open(archive, "wb") as f:
                for chunk in response.iter_bytes(1 << 20):
                    f.write(chunk)
                    done += len(chunk)
                    if total:
                        print(f"\r    {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
        print()
        if archive.suffix == ".bz2":
            print(f"[{name}] 解压到 {models_dir.relative_to(ROOT)}")
            with tarfile.open(archive, "r:bz2") as tar:
                tar.extractall(models_dir, filter="data")
            archive.unlink()
        print(f"[{name}] 完成：{expected.relative_to(ROOT)}")

    print("\n全部就绪。把 configs/app.yaml 里的 mode 改成 voice，再运行 python scripts/launch.py 即可语音对话。")


if __name__ == "__main__":
    main()
