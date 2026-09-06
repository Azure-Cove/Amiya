"""打扰频率和安静时段策略（骨架）。

allow(reason) 依次检查：
  1. 主动功能是否开启
  2. 当前是否在安静时段（quiet_hours，注意跨午夜）
  3. 距上次主动发言是否超过 cooldown_minutes
  4. 今天的次数是否已到 max_per_day
  5. Agent 是否正忙（state.is_busy）
全部通过才返回 True，并记录本次发言时间和计数。
"""

from datetime import datetime

from amiya.agent.state import AgentState
from amiya.config import ProactiveSettings


class InterruptionPolicy:

    def __init__(self, settings: ProactiveSettings, state: AgentState):
        self.settings = settings
        self.state = state
        self.last_spoke_at: datetime | None = None
        self.count_today = 0

    def allow(self, reason: str) -> bool:
        raise NotImplementedError
