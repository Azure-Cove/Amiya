"""打扰策略：让主动行为像陪伴而不像通知轰炸。

allow(reason) 依次检查：
  1. 主动功能是否开启
  2. Agent 是否正忙（正在回答博士）——任何原因都不能插话
  3. 提醒是博士明确要求的，到此为止直接放行
  4. 问候还要过：安静时段（可跨午夜）、距上次主动发言的冷却时间、当日次数上限
上次发言时间和当日计数记在状态文件里（和触发器共用一个文件，各改各的键），重启不清零。
"""

from datetime import datetime
from pathlib import Path

from amiya.agent.state import AgentState
from amiya.config import ProactiveSettings
from amiya.utils.jsonfile import load_json, update_json
from amiya.utils.time import now


class InterruptionPolicy:

    def __init__(self, settings: ProactiveSettings, state: AgentState, state_file: Path):
        self.settings = settings
        self.agent_state = state
        self.state_file = state_file
        self.state = load_json(state_file)

    def _in_quiet_hours(self, at: datetime) -> bool:
        start, end = self.settings.quiet_hours.start, self.settings.quiet_hours.end
        clock = at.strftime("%H:%M")
        if start <= end:                       # 例如 13:00-14:00
            return start <= clock < end
        return clock >= start or clock < end   # 跨午夜，例如 23:00-08:00

    def allow(self, reason: str, at: datetime | None = None) -> tuple[bool, str]:
        at = at or now()
        if not self.settings.enabled:
            return False, "主动功能已关闭"
        if self.agent_state.is_busy:
            return False, "正在对话中"
        if reason == "reminder":
            return True, "提醒不受打扰策略限制"
        if self._in_quiet_hours(at):
            return False, f"安静时段 {self.settings.quiet_hours.start}-{self.settings.quiet_hours.end}"
        last = self.state.get("last_spoke_at")
        if last and (at - datetime.fromisoformat(last)).total_seconds() < self.settings.cooldown_minutes * 60:
            return False, f"距上次主动发言不足 {self.settings.cooldown_minutes} 分钟"
        if self.state.get("count_date") == at.strftime("%Y-%m-%d") and self.state.get("count_today", 0) >= self.settings.max_per_day:
            return False, f"今天已主动发言 {self.settings.max_per_day} 次"
        return True, "允许"

    def record(self, at: datetime | None = None) -> None:
        """说了一句：更新上次发言时间和当日计数。"""
        at = at or now()
        today = at.strftime("%Y-%m-%d")
        count = self.state.get("count_today", 0) + 1 if self.state.get("count_date") == today else 1
        self.state = update_json(self.state_file, count_date=today, count_today=count, last_spoke_at=at.isoformat())
