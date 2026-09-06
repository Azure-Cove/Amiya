"""触发器（骨架）：判断"现在有没有值得主动开口的理由"。

每种触发条件是一个简单的判断，全部写在 check() 里按顺序看，返回第一个命中的原因。
候选：
  - idle：用户超过 idle_greeting_minutes 没互动
  - reminder_due：提醒到点（查 reminders 工具登记的列表）
  - schedule：固定时间（早安 / 晚安）
  - event：事件总线上收到的特定事件
"""

from amiya.agent.state import AgentState
from amiya.config import ProactiveSettings


class TriggerChecker:

    def __init__(self, settings: ProactiveSettings, state: AgentState):
        self.settings = settings
        self.state = state

    def check(self) -> str | None:
        """返回触发原因（如 "idle"），没有则返回 None。"""
        raise NotImplementedError
