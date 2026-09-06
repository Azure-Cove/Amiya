"""主动交互引擎：项目里第三处并发。main.py 用 asyncio.create_task(engine.run_forever()) 把它启动起来，
之后它和命令行 / 语音循环同时存在。

run_forever 的逻辑保持线性，每隔 check_interval_seconds：
  1. triggers.check()：有没有该开口的理由（提醒到点、到了问候时刻）
  2. policy.allow()：现在允不允许打扰（对话中、安静时段、冷却、当日上限）
  3. greetings.generate()：让模型说一两句
  4. say()：打印并播放，记进短期记忆；标记完成、记录发言
不允许时只记日志，提醒会留到下一次检查（比如等对话结束）。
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
        say: Callable[[str], Awaitable[None]],   # 把一句话说出去（打印、播放、记忆），由 main.py 注入
    ):
        self.settings = settings
        self.triggers = triggers
        self.policy = policy
        self.greetings = greetings
        self.say = say

    async def tick(self) -> bool:
        """检查一次；真的说了话返回 True。"""
        hit = self.triggers.check()
        if hit is None:
            return False
        reason, detail = hit
        allowed, why = self.policy.allow(reason)
        if not allowed:
            logger.info("有主动开口的理由（%s）但被策略拦下：%s", reason, why)
            return False
        text = await self.greetings.generate(reason, detail)
        await self.say(text)
        self.triggers.mark_done(reason, detail)
        self.policy.record()
        logger.info("主动发言（%s）：%s", reason, text)
        return True

    async def run_forever(self) -> None:
        while True:
            await asyncio.sleep(self.settings.check_interval_seconds)
            try:
                await self.tick()
            except Exception:
                logger.exception("主动行为引擎这一轮出错，下一轮继续")
