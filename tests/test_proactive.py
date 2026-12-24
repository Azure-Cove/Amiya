"""主动行为引擎的测试：提醒簿、触发器、打扰策略、问候生成、引擎一轮。全部用假模型、假时间，不联网。"""

import asyncio
from datetime import datetime, timedelta

from amiya.agent.state import AgentState
from amiya.config import GreetingSlot, ProactiveSettings, Prompts, QuietHours
from amiya.llm.base import ChatResponse, LLMClient, Message
from amiya.memory.manager import MemoryManager
from amiya.memory.short_term import ShortTermMemory
from amiya.proactive.engine import ProactiveEngine
from amiya.proactive.greetings import GreetingGenerator
from amiya.proactive.policy import InterruptionPolicy
from amiya.proactive.triggers import TriggerChecker
from amiya.tools.builtins.reminders import ReminderBook, ReminderTools
from amiya.utils.time import now

SETTINGS = ProactiveSettings(
    greetings=[GreetingSlot(name="morning", time="08:30", hint="早安"), GreetingSlot(name="night", time="22:30", hint="该睡了")],
    greeting_window_minutes=60, quiet_hours=QuietHours(start="23:00", end="08:00"), cooldown_minutes=30, max_per_day=2,
)
PROMPTS = Prompts(system="", persona="你是阿米娅", memory="", proactive="原因：{trigger}\n时间：{now}\n记忆：{memories}")


def at(clock: str, day: str = "2026-09-06") -> datetime:
    return datetime.fromisoformat(f"{day} {clock}").astimezone()


class FakeLLM(LLMClient):
    def __init__(self, reply): self.reply, self.messages = reply, None
    async def chat(self, messages, tools=None):
        self.messages = messages
        if isinstance(self.reply, Exception):
            raise self.reply
        return ChatResponse(Message(role="assistant", content=self.reply), {})
    async def chat_stream(self, messages, tools=None): yield ("text", "")
    async def embed(self, texts): return [[1.0] for _ in texts]
    async def close(self): pass


# ---------- 提醒簿与工具 ----------

def test_reminder_book_persists_and_reports_due(tmp_path):
    book = ReminderBook(tmp_path / "reminders.json")
    book.add(datetime(2026, 9, 7, 8, 0), "交报告")
    book.add(datetime(2026, 9, 6, 20, 0), "吃药")
    assert [r.text for r in book.pending()] == ["吃药", "交报告"]              # 按时间排序
    assert [r.text for r in book.due(datetime(2026, 9, 6, 20, 0))] == ["吃药"]   # 到点的才算
    assert book.due(datetime(2026, 9, 6, 19, 59)) == []

    reloaded = ReminderBook(tmp_path / "reminders.json")                     # 重启后还在
    assert len(reloaded.pending()) == 2
    reloaded.mark_done(2)
    assert [r.text for r in reloaded.pending()] == ["交报告"]
    assert reloaded.cancel(1) and not reloaded.cancel(99)
    assert ReminderBook(tmp_path / "reminders.json").pending() == []


def test_reminder_tools_validate_input(tmp_path):
    tools = ReminderTools(ReminderBook(tmp_path / "r.json"))
    assert "格式不对" in asyncio.run(tools.set_reminder("明天八点", "交报告"))
    assert "已经过去" in asyncio.run(tools.set_reminder("2020-01-01 08:00", "交报告"))
    future = (now() + timedelta(days=1)).strftime("%Y-%m-%d %H:%M")
    assert "已设置提醒 #1" in asyncio.run(tools.set_reminder(future, "交报告"))
    assert "交报告" in asyncio.run(tools.list_reminders())
    assert "已取消" in asyncio.run(tools.cancel_reminder(1))
    assert asyncio.run(tools.list_reminders()) == "没有待办的提醒"


# ---------- 触发器 ----------

def test_triggers_prefer_reminders_then_greet_once_per_day(tmp_path, monkeypatch):
    # mark_done() 读取当前日期，需与 check() 的模拟日期一致。
    monkeypatch.setattr("amiya.proactive.triggers.now", lambda: at("08:45"))
    book = ReminderBook(tmp_path / "r.json")
    checker = TriggerChecker(SETTINGS, book, tmp_path / "state.json")

    assert checker.check(at("12:00")) is None                        # 不在任何问候时刻
    assert checker.check(at("08:29")) is None                        # 还没到
    reason, slot = checker.check(at("08:45"))
    assert reason == "greeting" and slot.name == "morning"           # 到点，窗口内
    assert checker.check(at("09:45")) is None                        # 超过 60 分钟窗口不补

    checker.mark_done("greeting", slot)
    assert checker.check(at("08:50")) is None                        # 今天说过了
    assert TriggerChecker(SETTINGS, book, tmp_path / "state.json").check(at("08:50")) is None   # 重启也记得
    assert checker.check(at("08:50", "2026-09-07"))[1].name == "morning"                        # 第二天再说

    book.add(datetime(2026, 9, 6, 8, 40), "开会")
    reason, reminder = checker.check(at("08:45", "2026-09-07"))     # 提醒排在问候前面
    assert reason == "reminder" and reminder.text == "开会"
    checker.mark_done("reminder", reminder)
    assert checker.check(at("08:45", "2026-09-07"))[0] == "greeting"


# ---------- 打扰策略 ----------

def test_policy_quiet_hours_cooldown_and_daily_cap(tmp_path):
    state = AgentState()
    policy = InterruptionPolicy(SETTINGS, state, tmp_path / "state.json")

    assert policy.allow("greeting", at("23:30"))[0] is False        # 安静时段（跨午夜）
    assert policy.allow("greeting", at("07:00"))[0] is False
    assert policy.allow("reminder", at("23:30"))[0] is True         # 提醒不受限
    assert policy.allow("greeting", at("10:00"))[0] is True

    state.is_busy = True
    assert policy.allow("reminder", at("10:00")) == (False, "正在对话中")   # 对话中谁都不能插话
    state.is_busy = False

    policy.record(at("10:00"))
    assert "不足 30 分钟" in policy.allow("greeting", at("10:10"))[1]
    assert policy.allow("greeting", at("10:40"))[0] is True
    policy.record(at("10:40"))
    assert "已主动发言 2 次" in policy.allow("greeting", at("11:20"))[1]  # 当日上限
    assert policy.allow("greeting", at("11:20", "2026-09-07"))[0] is True  # 第二天清零

    assert InterruptionPolicy(SETTINGS, state, tmp_path / "state.json").allow("greeting", at("10:50"))[1].startswith("距上次")  # 重启不丢

    off = InterruptionPolicy(ProactiveSettings(enabled=False), state, tmp_path / "off.json")
    assert off.allow("reminder", at("10:00")) == (False, "主动功能已关闭")


def test_triggers_and_policy_share_state_file_without_clobbering(tmp_path):
    """两个对象各改各的键，谁也不会把对方刚写的内容覆盖掉。"""
    state_file = tmp_path / "state.json"
    checker = TriggerChecker(SETTINGS, ReminderBook(tmp_path / "r.json"), state_file)
    policy = InterruptionPolicy(SETTINGS, AgentState(), state_file)

    checker.mark_done("greeting", SETTINGS.greetings[0])
    policy.record(at("08:40"))
    checker.mark_done("greeting", SETTINGS.greetings[1])      # 触发器再写一次，策略的计数必须还在
    policy.record(at("22:40"))

    reloaded = InterruptionPolicy(SETTINGS, AgentState(), state_file)
    assert reloaded.state["count_today"] == 2 and reloaded.state["fired"] == {"morning": now().strftime("%Y-%m-%d"), "night": now().strftime("%Y-%m-%d")}
    assert TriggerChecker(SETTINGS, ReminderBook(tmp_path / "r.json"), state_file).fired == reloaded.state["fired"]


# ---------- 问候生成 ----------

def make_memory():
    return MemoryManager(ShortTermMemory(max_turns=5))


def test_greeting_uses_model_and_falls_back(tmp_path):
    slot = GreetingSlot(name="morning", time="08:30", hint="早安")
    reminder = ReminderBook(tmp_path / "r.json").add(datetime(2026, 9, 6, 8, 0), "交报告")

    llm = FakeLLM("“早上好，博士。”")
    text = asyncio.run(GreetingGenerator(llm, PROMPTS, make_memory()).generate("greeting", slot))
    assert text == "早上好，博士。"                                       # 去掉引号
    assert llm.messages[0].role == "system" and "早安" in llm.messages[0].content and "你是阿米娅" in llm.messages[0].content

    good = FakeLLM("博士，该交报告了哦。")
    assert asyncio.run(GreetingGenerator(good, PROMPTS, make_memory()).generate("reminder", reminder)) == "博士，该交报告了哦。"
    lost = FakeLLM("博士，有个事情要做。")                                # 提醒内容被模型弄丢：保底
    assert asyncio.run(GreetingGenerator(lost, PROMPTS, make_memory()).generate("reminder", reminder)) == "博士，提醒你：交报告"
    broken = FakeLLM(RuntimeError("网络断了"))
    assert asyncio.run(GreetingGenerator(broken, PROMPTS, make_memory()).generate("reminder", reminder)) == "博士，提醒你：交报告"
    assert asyncio.run(GreetingGenerator(FakeLLM(""), PROMPTS, make_memory()).generate("greeting", slot)) == "博士，我在这儿陪着你。"


# ---------- 引擎一轮 ----------

def test_engine_tick_speaks_marks_and_records(tmp_path):
    book = ReminderBook(tmp_path / "r.json")
    book.add(datetime(2020, 1, 1, 0, 0), "喝水")       # 早就到点了
    state = AgentState()
    spoken = []

    async def say(text): spoken.append(text)

    engine = ProactiveEngine(
        SETTINGS, TriggerChecker(SETTINGS, book, tmp_path / "s.json"),
        InterruptionPolicy(SETTINGS, state, tmp_path / "s.json"),
        GreetingGenerator(FakeLLM("博士，记得喝水。"), PROMPTS, make_memory()), say,
    )
    state.is_busy = True
    assert asyncio.run(engine.tick()) is False and spoken == []       # 对话中：先不说，提醒留着
    state.is_busy = False
    assert asyncio.run(engine.tick()) is True and spoken == ["博士，记得喝水。"]
    assert book.pending() == []                                       # 说过的提醒标记完成
    assert asyncio.run(engine.tick()) is False and len(spoken) == 1   # 不会重复说
