"""本机状态和系统工具：当前时间、CPU / 内存 / 磁盘 / 电量。

都是只读的普通工具，不需要确认。每个工具是一个 async 函数，返回给模型看的一段短文字。
"""

import asyncio
from pathlib import Path

import psutil

from amiya.tools.registry import Tool, ToolRegistry
from amiya.utils.time import format_for_prompt, now

NO_PARAMS = {"type": "object", "properties": {}}


async def get_current_time() -> str:
    return format_for_prompt(now())


async def get_system_status() -> str:
    # cpu_percent 要采样半秒才有意义，是阻塞调用，放到线程里
    cpu = await asyncio.to_thread(psutil.cpu_percent, 0.5)
    mem = psutil.virtual_memory()
    disk = psutil.disk_usage(Path.cwd().anchor)
    parts = [
        f"CPU 使用率 {cpu:.0f}%",
        f"内存已用 {mem.used / 1e9:.1f} GB / {mem.total / 1e9:.1f} GB（{mem.percent:.0f}%）",
        f"磁盘 {Path.cwd().anchor} 剩余 {disk.free / 1e9:.0f} GB",
    ]
    battery = psutil.sensors_battery()
    if battery is not None:
        parts.append(f"电池 {battery.percent:.0f}%（{'充电中' if battery.power_plugged else '未充电'}）")
    return "，".join(parts)


def register(registry: ToolRegistry) -> None:
    registry.register(Tool(
        name="get_current_time",
        description="获取当前的日期、星期和时间",
        parameters=NO_PARAMS,
        handler=get_current_time,
    ))
    registry.register(Tool(
        name="get_system_status",
        description="查看这台电脑的 CPU 使用率、内存、磁盘剩余空间和电池状态",
        parameters=NO_PARAMS,
        handler=get_system_status,
    ))
