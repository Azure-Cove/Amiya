"""一键启动：先确保 GSVI 语音服务在跑，再启动 Amiya。

用法（项目根目录）：
    python scripts/launch.py               GSVI 没在跑就先拉起它，然后启动 Amiya
    python scripts/launch.py --gsvi-only   只启动 GSVI，不启动 Amiya（常驻节点用）
    python scripts/launch.py --no-gsvi     不管 GSVI，直接启动 Amiya（比如语音服务在别的机器上）
    python scripts/launch.py --stop-gsvi   停止由本脚本启动的 GSVI

流程是线性的：探测 -> 需要的话启动并等待就绪 -> 运行 Amiya。
GSVI 一旦启动就作为常驻服务留在后台，它的输出写到 logs/gsvi.log，Amiya 退出不会关掉它。
Windows 和 Linux/macOS 走同一份代码，差别只在"怎么让子进程脱离当前终端"那几行。
"""

import argparse
import asyncio
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))     # 让下面能 import amiya，不需要设置 PYTHONPATH

from amiya.config import load_settings    # noqa: E402  必须在 sys.path 改完之后导入
from amiya.main import main as run_amiya  # noqa: E402

PID_FILE = ROOT / "data" / "state" / "gsvi.pid"


def gsvi_is_up(base_url: str) -> bool:
    """GSVI 的 /version 能否响应。"""
    try:
        return httpx.get(f"{base_url}/version", timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="启动 GSVI 语音服务与 Amiya")
    parser.add_argument("--gsvi-only", action="store_true", help="只启动 GSVI")
    parser.add_argument("--no-gsvi", action="store_true", help="不启动也不检查 GSVI")
    parser.add_argument("--stop-gsvi", action="store_true", help="停止由本脚本启动的 GSVI")
    args = parser.parse_args()

    settings = load_settings()
    base_url = settings.tts.base_url
    gsvi = settings.gsvi

    # ---- 停止 GSVI ----
    if args.stop_gsvi:
        if not PID_FILE.exists():
            print("没有找到 GSVI 的 pid 文件，它可能不是由本脚本启动的。")
            return
        pid = int(PID_FILE.read_text().strip())
        try:
            os.kill(pid, signal.SIGTERM)
            print(f"已停止 GSVI（pid {pid}）")
        except OSError as e:
            print(f"停止失败：{e}（进程可能已经不在了）")
        PID_FILE.unlink()
        return

    # ---- 确保 GSVI 在跑 ----
    if not args.no_gsvi:
        parsed = urlparse(base_url)
        port = parsed.port or 8000
        if gsvi_is_up(base_url):
            print(f"GSVI 已在运行：{base_url}")
        elif parsed.hostname not in ("127.0.0.1", "localhost"):
            print(f"GSVI 未响应：{base_url}。它在别的机器上，请到那台机器上启动。")
            sys.exit(1)
        elif not gsvi.auto_start:
            print(f"GSVI 未运行：{base_url}。app.yaml 里 auto_start 为 false，请手动启动。")
            sys.exit(1)
        else:
            gsvi_dir = ROOT / gsvi.dir
            python = Path(gsvi.python)
            if not python.is_absolute():
                python = gsvi_dir / python
            if not (gsvi_dir / "gsvi.py").exists() or not python.exists():
                print(f"找不到 GSVI：目录 {gsvi_dir}，解释器 {python}。请检查 app.yaml 的 gsvi 配置。")
                sys.exit(1)

            # 和整合包自带的 gsvi.bat 做同样的事：把 runtime 放到 PATH 最前面，在整合包目录里启动
            env = os.environ.copy()
            env["PATH"] = str(python.parent) + os.pathsep + env.get("PATH", "")
            log_path = ROOT / settings.app.log_dir / "gsvi.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_file = open(log_path, "ab")

            # 让 GSVI 脱离当前终端：这样关掉 Amiya 的窗口它也继续跑
            if sys.platform == "win32":
                detach = {"creationflags": subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP}
            else:
                detach = {"start_new_session": True}

            proc = subprocess.Popen(
                [str(python), "gsvi.py", "-s", gsvi.bind_host, "-p", str(port)],
                cwd=gsvi_dir,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                **detach,
            )
            PID_FILE.parent.mkdir(parents=True, exist_ok=True)
            PID_FILE.write_text(str(proc.pid))
            print(f"正在启动 GSVI（pid {proc.pid}），模型加载需要一会儿，日志见 {log_path.relative_to(ROOT)}")

            started_at = time.time()
            while True:
                if proc.poll() is not None:
                    print(f"\nGSVI 进程意外退出（返回码 {proc.returncode}），请查看日志。")
                    sys.exit(1)
                if gsvi_is_up(base_url):
                    break
                if time.time() - started_at > gsvi.startup_timeout_seconds:
                    print(f"\n等待 GSVI 超过 {gsvi.startup_timeout_seconds} 秒仍未就绪，请查看日志。")
                    sys.exit(1)
                print(".", end="", flush=True)
                time.sleep(2)
            print(f"\nGSVI 就绪，用时 {time.time() - started_at:.0f} 秒")

    if args.gsvi_only:
        return

    # ---- 启动 Amiya ----
    asyncio.run(run_amiya())


if __name__ == "__main__":
    main()
