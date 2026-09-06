"""触发器：判断"现在有没有值得主动开口的理由"。

check() 按顺序看，返回第一个命中的 (原因, 细节)，没有就返回 None：
  1. 提醒到点：("reminder", Reminder)
  2. 固定时刻问候：("greeting", GreetingSlot)。到了预定时刻、今天还没说过、且没超过 greeting_window_minutes
     （刚开机时不补早安）。今天说过哪些记在状态文件的 fired 键里，重启不会重复说。
"""

from datetime import datetime
from pathlib import Path

from amiya.config import ProactiveSettings
from amiya.tools.builtins.reminders import ReminderBook
from amiya.utils.jsonfile import load_json, update_json
from amiya.utils.time import now


class TriggerChecker:

    def __init__(self, settings: ProactiveSettings, reminders: ReminderBook, state_file: Path):
        self.settings = settings
        self.reminders = reminders
        self.state_file = state_file
        self.fired: dict[str, str] = load_json(state_file).get("fired", {})   # {问候名: "YYYY-MM-DD"}

    def check(self, at: datetime | None = None):
        at = at or now()
        due = self.reminders.due(at)
        if due:
            return "reminder", due[0]

        today = at.strftime("%Y-%m-%d")
        for slot in self.settings.greetings:
            hour, minute = (int(x) for x in slot.time.split(":"))
            scheduled = at.replace(hour=hour, minute=minute, second=0, microsecond=0)
            minutes_late = (at - scheduled).total_seconds() / 60
            if 0 <= minutes_late <= self.settings.greeting_window_minutes and self.fired.get(slot.name) != today:
                return "greeting", slot
        return None

    def mark_done(self, reason: str, detail) -> None:
        """说完了：提醒标记完成，问候记下今天已说。"""
        if reason == "reminder":
            self.reminders.mark_done(detail.id)
        else:
            self.fired[detail.name] = now().strftime("%Y-%m-%d")
            update_json(self.state_file, fired=self.fired)
