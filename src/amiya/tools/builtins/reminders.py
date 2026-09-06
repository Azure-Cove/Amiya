"""提醒工具：博士说"明天早上八点提醒我交报告"，模型把时间换算成具体时刻后调用 set_reminder。

提醒存在 data/state/reminders.json 里，一个列表，每条 {id, when, text, created_at, done}，重启不丢，
用任何文本编辑器都能看和改。到点后由主动行为引擎（proactive/）负责开口，这里只管登记和查询。
时间格式统一用 "YYYY-MM-DD HH:MM"，模型知道当前时间（system 提示里有），由它来算"明天""下周三"是几号。
"""

import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from amiya.tools.registry import Tool, ToolRegistry
from amiya.utils.time import now

logger = logging.getLogger(__name__)


@dataclass
class Reminder:
    id: int
    when: str          # "YYYY-MM-DD HH:MM"
    text: str
    created_at: str
    done: bool = False


class ReminderBook:

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.reminders: list[Reminder] = []
        if self.path.exists():
            self.reminders = [Reminder(**item) for item in json.loads(self.path.read_text(encoding="utf-8"))]

    def _save(self) -> None:
        self.path.write_text(json.dumps([asdict(r) for r in self.reminders], ensure_ascii=False, indent=2), encoding="utf-8")

    def add(self, when: datetime, text: str) -> Reminder:
        reminder = Reminder(id=max((r.id for r in self.reminders), default=0) + 1,
                            when=when.strftime("%Y-%m-%d %H:%M"), text=text.strip(), created_at=now().isoformat())
        self.reminders.append(reminder)
        self._save()
        return reminder

    def pending(self) -> list[Reminder]:
        return sorted((r for r in self.reminders if not r.done), key=lambda r: r.when)

    def due(self, at: datetime) -> list[Reminder]:
        """到了时间还没说过的提醒。"""
        stamp = at.strftime("%Y-%m-%d %H:%M")
        return [r for r in self.pending() if r.when <= stamp]

    def mark_done(self, reminder_id: int) -> None:
        for r in self.reminders:
            if r.id == reminder_id:
                r.done = True
        self._save()

    def cancel(self, reminder_id: int) -> bool:
        before = len(self.reminders)
        self.reminders = [r for r in self.reminders if r.id != reminder_id]
        self._save()
        return len(self.reminders) < before


class ReminderTools:

    def __init__(self, book: ReminderBook):
        self.book = book

    async def set_reminder(self, when: str, text: str) -> str:
        try:
            moment = datetime.strptime(when.strip(), "%Y-%m-%d %H:%M")
        except ValueError:
            return f"时间格式不对：{when}。请用 YYYY-MM-DD HH:MM，例如 2026-09-07 08:00"
        if moment <= now().replace(tzinfo=None):
            return f"{when} 已经过去了，请给一个将来的时间"
        reminder = self.book.add(moment, text)
        return f"已设置提醒 #{reminder.id}：{reminder.when} {reminder.text}"

    async def list_reminders(self) -> str:
        pending = self.book.pending()
        if not pending:
            return "没有待办的提醒"
        return "\n".join(f"#{r.id} {r.when} {r.text}" for r in pending)

    async def cancel_reminder(self, reminder_id: int) -> str:
        return f"已取消提醒 #{reminder_id}" if self.book.cancel(int(reminder_id)) else f"没有编号为 {reminder_id} 的提醒"


def register(registry: ToolRegistry, book: ReminderBook) -> None:
    tools = ReminderTools(book)
    registry.register(Tool(
        name="set_reminder",
        description="设一个提醒，到时间阿米娅会主动开口说。when 必须是具体时刻，格式 YYYY-MM-DD HH:MM，由你根据当前时间换算",
        parameters={"type": "object", "properties": {
            "when": {"type": "string", "description": "提醒时刻，例如 2026-09-07 08:00"},
            "text": {"type": "string", "description": "提醒内容，一句话"}}, "required": ["when", "text"]},
        handler=tools.set_reminder,
    ))
    registry.register(Tool(name="list_reminders", description="列出所有待办的提醒", parameters={"type": "object", "properties": {}},
                           handler=tools.list_reminders))
    registry.register(Tool(
        name="cancel_reminder", description="取消一个提醒，先用 list_reminders 看编号",
        parameters={"type": "object", "properties": {"reminder_id": {"type": "integer", "description": "提醒编号"}}, "required": ["reminder_id"]},
        handler=tools.cancel_reminder,
    ))
