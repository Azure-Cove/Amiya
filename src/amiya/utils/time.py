"""时间相关的小工具。全项目统一用本地时区、带 tzinfo 的 datetime。"""

from datetime import datetime


def now() -> datetime:
    """当前本地时间（带时区信息）。"""
    return datetime.now().astimezone()


def format_for_prompt(dt: datetime) -> str:
    """给模型看的时间格式，例如：2026年9月5日 星期六 14:30。"""
    weekdays = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
    return f"{dt.year}年{dt.month}月{dt.day}日 {weekdays[dt.weekday()]} {dt:%H:%M}"


def format_date_short(iso_text: str) -> str:
    """把 ISO 时间字符串变成简短日期，例如 9月6日；不是今年的带上年份，例如 2025年12月1日。"""
    dt = datetime.fromisoformat(iso_text)
    if dt.year == now().year:
        return f"{dt.month}月{dt.day}日"
    return f"{dt.year}年{dt.month}月{dt.day}日"
