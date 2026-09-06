"""主动交互引擎（骨架）。

这是项目里唯一一个"在后台持续运行"的东西。main.py 用
    asyncio.create_task(engine.run_forever())
把它启动起来，之后它和命令行/语音循环同时存在。

run_forever 的逻辑保持线性：
  每隔 check_interval_seconds
    1. 让 triggers 检查有没有该触发的事情（时间到了、用户很久没说话、提醒到点……）
    2. 有的话问 policy 现在允不允许打扰（安静时段、冷却、当日次数）
    3. 允许的话让 greetings 生成一句话，交给 speak 播出去
"""

import asyncio
import logging
from typing import Awaitable, Callable

from amiya.config import ProactiveSettings
from amiya.proactive.greetings import GreetingGenerator
from amiya.proactive.policy import InterruptionPolicy
from amiya.proactive.triggers import TriggerChecker

logger = logging.getLogger(__name__)


class ProactiveEngine:

    def __init__(
        self,
        settings: ProactiveSettings,
        triggers: TriggerChecker,
        policy: InterruptionPolicy,
        greetings: GreetingGenerator,
        speak: Callable[[str], Awaitable[None]],   # 播报函数，由 main.py 注入
    ):
        self.settings = settings
        self.triggers = triggers
        self.policy = policy
        self.greetings = greetings
        self.speak = speak

    async def run_forever(self) -> None:
        while True:
            await asyncio.sleep(self.settings.check_interval_seconds)
            raise NotImplementedError("TODO: triggers.check -> policy.allow -> greetings.generate -> speak")
