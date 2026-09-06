"""对话归纳：从一轮对话里提取值得长期记住的信息。

extract() 把这一轮的用户话和回复交给模型，用 configs/prompts/memory.md 里的提示词，
要求它只输出一个 JSON 数组。模型偶尔会在前后加解释或代码块标记，所以解析时只截取
第一个 "[" 到最后一个 "]" 之间的部分；解析失败就当作"没有值得记的"，记一条警告，不影响对话。

compress()（定期把零碎记忆合并成更少的几条）尚未实现。
"""

import json
import logging

from amiya.llm.base import LLMClient, Message

logger = logging.getLogger(__name__)

KINDS = {"preference", "person", "plan", "event", "fact"}


class MemorySummarizer:

    def __init__(self, llm: LLMClient, prompt: str):
        self.llm = llm
        self.prompt = prompt

    async def extract(self, user_text: str, reply: str) -> list[dict]:
        """返回 [{"content": 一句话, "kind": 类型, "importance": 0到1}, ...]，没有则返回 []。"""
        messages = [
            Message(role="system", content=self.prompt),
            Message(role="user", content=f"博士：{user_text}\n阿米娅：{reply}"),
        ]
        response = await self.llm.chat(messages)
        text = response.message.content

        start, end = text.find("["), text.rfind("]")
        if start == -1 or end == -1 or end < start:
            logger.warning("记忆提取的输出里没有 JSON 数组：%s", text[:120])
            return []
        try:
            items = json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            logger.warning("记忆提取的输出不是合法 JSON：%s", text[:120])
            return []

        facts = []
        for item in items:
            if not isinstance(item, dict):
                continue
            content = str(item.get("content", "")).strip()
            if not content:
                continue
            kind = item.get("kind") if item.get("kind") in KINDS else "fact"
            try:
                importance = min(max(float(item.get("importance", 0.5)), 0.0), 1.0)
            except (TypeError, ValueError):
                importance = 0.5
            facts.append({"content": content, "kind": kind, "importance": importance})
        return facts

    async def compress(self) -> None:
        """把相似或过时的记忆合并。TODO"""
        raise NotImplementedError
