"""摸清 Live2D 模型里那些没名字的参数（Param6、Param38…）各管什么。

原理：VTube Studio 的插件接口不能直接改 Live2D 参数，但"表情文件"（.exp3.json）可以。
本脚本给每个无名参数生成一个探针表情（把它设成 1 或 -1），重新载入模型让 VTube Studio 认到这些文件，
然后一个一个打开，你看着模型说出变化，脚本把你的描述记到 data/state/vtube_params.json。
摸清之后用 --cleanup 删掉探针文件。

    python scripts/vtube_probe.py                    逐个试，输入描述回车；直接回车 = 没看出来；q 退出（下次从没记录的继续）
    python scripts/vtube_probe.py --only Param6 Param7   只试这几个
    python scripts/vtube_probe.py --cleanup          删掉探针表情并重新载入模型
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from amiya.avatar.vtube import VTubeStudio  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TOKEN_FILE = ROOT / "data" / "state" / "vtube_token.json"
NOTES_FILE = ROOT / "data" / "state" / "vtube_params.json"
MODEL_DIR = Path("D:/Steam/steamapps/common/VTube Studio/VTube Studio_Data/StreamingAssets/Live2DModels/Amiya_vts")
NAMED_PREFIXES = ("ParamAngle", "ParamEye", "ParamBrow", "ParamMouth", "ParamBody", "ParamBreath", "ParamHair", "ParamCheek", "Param_Angle")


def probe_file(param_id: str, value: float) -> Path:
    return MODEL_DIR / f"probe_{param_id}_{'neg' if value < 0 else 'pos'}.exp3.json"


def write_probes(params: list[dict]) -> int:
    """给每个无名参数写探针表情：范围含负数的写两个（1 和 -1），否则一个。返回写了几个文件。"""
    count = 0
    for p in params:
        for value in ([1.0, -1.0] if p["min"] < 0 else [1.0]):
            probe_file(p["name"], value).write_text(json.dumps({
                "Type": "Live2D Expression", "FadeInTime": 0.2,
                "Parameters": [{"Id": p["name"], "Value": value * (p["max"] if value > 0 else -p["min"]), "Blend": "Overwrite"}],
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            count += 1
    return count


async def reload_model(vts: VTubeStudio) -> None:
    """让 VTube Studio 重新载入当前模型，新放进去的表情文件才会被认到。"""
    model = await vts.request("CurrentModelRequest")
    await vts.request("ModelLoadRequest", {"modelID": model["modelID"]})
    await asyncio.sleep(3)


async def main() -> None:
    global MODEL_DIR
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", help="只试这些参数")
    parser.add_argument("--cleanup", action="store_true", help="删掉探针表情并重新载入模型")
    parser.add_argument("--model-dir", default=str(MODEL_DIR))
    args = parser.parse_args()
    MODEL_DIR = Path(args.model_dir)

    vts = VTubeStudio(token_file=TOKEN_FILE)
    await vts.connect()
    try:
        if args.cleanup:
            removed = [p for p in MODEL_DIR.glob("probe_*.exp3.json")]
            for p in removed:
                p.unlink()
            await reload_model(vts)
            print(f"已删除 {len(removed)} 个探针文件并重新载入模型。")
            return

        # 无名参数 = 名字不属于标准前缀的那些；作者起的名字从 cdi3.json 里取
        live2d = (await vts.request("Live2DParameterListRequest"))["parameters"]
        params = [p for p in live2d if not p["name"].startswith(NAMED_PREFIXES)]
        if args.only:
            params = [p for p in params if p["name"] in args.only]
        labels = {}
        for cdi in MODEL_DIR.glob("*.cdi3.json"):
            labels = {p["Id"]: p["Name"] for p in json.loads(cdi.read_text(encoding="utf-8")).get("Parameters", [])}

        print(f"写入 {write_probes(params)} 个探针表情，重新载入模型…")
        await reload_model(vts)
        known = {e["file"] for e in await vts.expressions()}
        notes = json.loads(NOTES_FILE.read_text(encoding="utf-8")) if NOTES_FILE.exists() else {}

        print("看着模型。每一步打开一个参数，输入你看到的变化后回车；直接回车 = 没看出来；q 退出。\n")
        for p in params:
            if p["name"] in notes and not args.only:
                continue
            note = {"label": labels.get(p["name"], "")}
            for value in ([1.0, -1.0] if p["min"] < 0 else [1.0]):
                file = probe_file(p["name"], value).name
                if file not in known:
                    print(f"  VTube Studio 没认到 {file}，跳过")
                    continue
                await vts.set_expression(file, True)
                answer = await asyncio.to_thread(input, f"{p['name']}（作者叫 {note['label'] or '?'}）= {value:+.0f}  看到什么？> ")
                await vts.set_expression(file, False)
                if answer.strip().lower() == "q":
                    NOTES_FILE.write_text(json.dumps(notes, ensure_ascii=False, indent=2), encoding="utf-8")
                    print(f"已保存到 {NOTES_FILE}，下次接着试。")
                    return
                note[f"at_{value:+.0f}"] = answer.strip()
            notes[p["name"]] = note
            NOTES_FILE.parent.mkdir(parents=True, exist_ok=True)
            NOTES_FILE.write_text(json.dumps(notes, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n全部试完，记录在 {NOTES_FILE}。跑 python scripts/vtube_probe.py --cleanup 删掉探针文件。")
    finally:
        await vts.close()


if __name__ == "__main__":
    asyncio.run(main())
