"""问候与寒暄生成：用 configs/prompts/proactive.md 让模型说一两句。

提醒也交给模型换个自然的说法，但提示词要求把提醒内容完整说出来；模型出错或输出为空时退回固定句子，
提醒绝不能因为模型抽风而丢掉。
"""

import logging

from amiya.config import Prompts
from amiya.llm.base import LLMClient, Message
from amiya.memory.manager import MemoryManager
from amiya.utils.time import format_for_prompt, now

logger = logging.getLogger(__name__)


class GreetingGenerator:

    def __init__(self, llm: LLMClient, prompts: Prompts, memory: MemoryManager):
        self.llm = llm
        self.prompts = prompts
        self.memory = memory

    async def generate(self, reason: str, detail) -> str:
        """reason 是 reminder 或 greeting，detail 分别是 Reminder 或 GreetingSlot。"""
        if reason == "reminder":
            trigger = f"提醒到点。提醒内容：{detail.text}（设于 {detail.when}）"
            fallback = f"博士，提醒你：{detail.text}"
        else:
            trigger = f"固定时刻问候（{detail.time}）：{detail.hint}"
            fallback = "博士，我在这儿陪着你。"

        memories = await self.memory.recall(detail.text if reason == "reminder" else detail.hint)
        prompt = self.prompts.proactive.format(
            trigger=trigger, now=format_for_prompt(now()),
            memories="\n".join(f"- {m}" for m in memories) or "（暂无）",
        )
        try:
            response = await self.llm.chat([
                Message(role="system", content=f"{self.prompts.persona}\n\n{prompt}"),
                Message(role="user", content="请说吧。"),
            ])
            text = response.message.content.strip().strip("\"'“”")
        except Exception as e:
            logger.warning("主动发言生成失败，用固定句子：%s", e)
            text = ""
        if not text or (reason == "reminder" and detail.text not in text):
            return fallback           # 空回复，或提醒内容被改掉了：用固定句子保底
        return text
