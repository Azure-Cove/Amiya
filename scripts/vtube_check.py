"""VTube Studio 联调脚本：确认 Amiya 能连上它、看到模型、动嘴、换表情。

先在 VTube Studio 里：设置 -> 第一页往下找 "VTube Studio API" -> 打开 "Start API"（端口 8001），并且已经载入模型。

    python scripts/vtube_check.py                    连接、鉴权（首次会弹窗）、打印模型名、表情、快捷键
    python scripts/vtube_check.py --mouth            嘴巴一张一合 3 秒（验证参数注入接到了口型上）
    python scripts/vtube_check.py --wav data/audio/xxx.wav   本机播放这个 wav，同时按音量驱动口型
    python scripts/vtube_check.py --expression 文件名.exp3.json [--off]   开 / 关一个表情
    python scripts/vtube_check.py --hotkey 快捷键名                        触发一个快捷键
    python scripts/vtube_check.py --emotions                 把 configs/avatar.yaml 里的情绪预设轮流演一遍，每个 4 秒
    python scripts/vtube_check.py --emotion 开心 [--wav x.wav]   摆一个情绪 8 秒（可同时播 wav 看口型）；改完 yaml 再跑
"""

import argparse
import asyncio
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from amiya.avatar.vtube import VTubeStudio  # noqa: E402

TOKEN_FILE = Path(__file__).resolve().parents[1] / "data" / "state" / "vtube_token.json"


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--mouth", action="store_true", help="嘴巴一张一合 3 秒")
    parser.add_argument("--wav", help="播放这个 wav 并同步口型")
    parser.add_argument("--gain", type=float, default=1.5, help="口型幅度，默认 1.5")
    parser.add_argument("--expression", help="表情文件名（.exp3.json）")
    parser.add_argument("--off", action="store_true", help="和 --expression 一起用：关闭而不是打开")
    parser.add_argument("--hotkey", help="快捷键名字")
    parser.add_argument("--emotions", action="store_true", help="轮流演一遍全部情绪预设")
    parser.add_argument("--emotion", help="摆一个情绪 8 秒")
    args = parser.parse_args()

    vts = VTubeStudio(args.host, args.port, TOKEN_FILE)
    try:
        await vts.connect()
    except Exception as e:
        print(f"连不上 VTube Studio（{e}）。请确认它在运行、设置里打开了 Start API、端口是 {args.port}。")
        return
    try:
        print(f"已连接。当前模型：{await vts.model_name() or '（没有载入模型）'}")
        if args.emotions or args.emotion:
            from amiya.avatar.puppeteer import Puppeteer
            from amiya.config import load_settings
            puppet = Puppeteer(vts, load_settings().avatar)
            sender = asyncio.create_task(puppet.run_forever())
            names = [args.emotion] if args.emotion else list(puppet.settings.emotions)
            for name in names:
                puppet.set_emotion(name)
                print(f"现在是：{name}", flush=True)
                if args.wav:
                    from amiya.audio.player import AudioPlayer
                    await asyncio.gather(asyncio.to_thread(AudioPlayer().play, Path(args.wav)), puppet.lipsync(Path(args.wav)))
                else:
                    await asyncio.sleep(8 if args.emotion else 4)
            puppet.set_emotion(puppet.settings.default_emotion)
            await asyncio.sleep(0.5)
            sender.cancel()
        elif args.mouth:
            print("嘴巴一张一合 3 秒…")
            for i in range(90):
                await vts.set_parameters({"MouthOpen": (1 - math.cos(i / 90 * math.pi * 6)) / 2})   # 3 个来回
                await asyncio.sleep(1 / 30)
            await vts.set_parameters({"MouthOpen": 0.0})
        elif args.wav:
            from amiya.audio.player import AudioPlayer
            print(f"播放 {args.wav} 并同步口型…")
            await asyncio.gather(asyncio.to_thread(AudioPlayer().play, Path(args.wav)), vts.lipsync(Path(args.wav), args.gain))
        elif args.expression:
            await vts.set_expression(args.expression, not args.off)
            print(f"表情 {args.expression} 已{'关闭' if args.off else '打开'}")
        elif args.hotkey:
            hotkeys = {h["name"]: h["id"] for h in await vts.hotkeys()}
            if args.hotkey not in hotkeys:
                print(f"没有叫 {args.hotkey} 的快捷键，可用的：{', '.join(hotkeys) or '（无）'}")
            else:
                await vts.trigger_hotkey(hotkeys[args.hotkey])
                print(f"已触发快捷键 {args.hotkey}")
        else:
            expressions = await vts.expressions()
            print(f"表情 {len(expressions)} 个：")
            for e in expressions:
                print(f"  {'[开] ' if e['active'] else ''}{e['name']}  文件 {e['file']}")
            hotkeys = await vts.hotkeys()
            print(f"快捷键 {len(hotkeys)} 个：")
            for h in hotkeys:
                print(f"  {h['name']}（{h['type']}）")
            print("\n把上面这两段贴给我，我来定表情和情绪标签的对应关系。")
    finally:
        await vts.close()


if __name__ == "__main__":
    asyncio.run(main())
