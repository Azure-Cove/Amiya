"""日志初始化。

完整日志（按配置的级别）写到 logs/amiya.log；控制台只显示 WARNING 及以上，
避免 INFO 日志和命令行里正在流式打印的回复挤在一起。
"""

import logging
from pathlib import Path


def setup_logging(log_dir: Path, level: str = "INFO") -> None:
    """配置根 logger。之后任何模块用 logging.getLogger(__name__) 取到的 logger 都会生效。"""
    log_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")

    file_handler = logging.FileHandler(log_dir / "amiya.log", encoding="utf-8")
    file_handler.setFormatter(fmt)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(fmt)
    console_handler.setLevel(logging.WARNING)

    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.handlers.clear()
    root.addHandler(file_handler)
    root.addHandler(console_handler)

    # httpx 每个请求都打一行 INFO，太吵，压到 WARNING
    logging.getLogger("httpx").setLevel(logging.WARNING)
