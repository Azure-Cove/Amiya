"""内部事件的数据结构。

事件是模块之间松耦合通信的方式：比如"用户说了一句话"、"工具执行完成"、"提醒到点"，
发出者不关心谁会处理。主动行为引擎主要靠订阅这些事件工作。
"""

from dataclasses import dataclass, field
from datetime import datetime

from amiya.utils.time import now


@dataclass
class Event:
    type: str                                  # 例如 "user_input" / "reply_sent" / "reminder_due"
    payload: dict = field(default_factory=dict)
    at: datetime = field(default_factory=now)
