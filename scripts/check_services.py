
"""检查硅基流动和 GSVI 两个外部服务是否可用。

用法（项目根目录）：python scripts/check_services.py
"""

import os
import sys
from pathlib import Path

import httpx
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    load_dotenv(ROOT / ".env")
    models = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text(encoding="utf-8"))
    ok = True

    # 1. 硅基流动：列出模型，顺便验证 key
    api_key = os.environ.get("SILICONFLOW_API_KEY", "")
    if not api_key:
        print("[硅基流动] 未找到 SILICONFLOW_API_KEY，请先配置 .env")
        ok = False
    else:
        try:
            r = httpx.get(
                f"{models['llm']['base_url']}/models",
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=15,
            )
            r.raise_for_status()
            ids = {m["id"] for m in r.json().get("data", [])}
            for name in (models["llm"]["model"], models["embedding"]["model"]):
                status = "可用" if name in ids else "列表里没有（可能仍可调用，请实际测试）"
                print(f"[硅基流动] {name}: {status}")
        except Exception as e:
            print(f"[硅基流动] 连接失败：{e}")
            ok = False

    # 2. GSVI：阿米娅模型是否存在
    tts = models["tts"]
    try:
        r = httpx.get(f"{tts['base_url']}/models/{tts['version']}", timeout=8)
        r.raise_for_status()
        available = r.json().get("models", {})
        if tts["model_name"] in available:
            emotions = available[tts["model_name"]].get(tts["text_lang"], [])
            print(f"[GSVI] 模型 {tts['model_name']} 可用，情感：{emotions}")
        else:
            print(f"[GSVI] 未找到模型 {tts['model_name']}，服务上有：{list(available)}")
            ok = False
    except Exception as e:
        print(f"[GSVI] 连接失败：{e}")
        ok = False

    print("全部正常" if ok else "存在问题，请检查上面的输出")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
