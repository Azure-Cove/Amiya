"""对话归纳：从一轮对话里提取值得长期记住的信息；把同一件事的新旧两种说法合并成一句。

extract() 把博士这一句话和当前时间交给模型，用 configs/prompts/memory.md 里的提示词，
要求它只输出一个 JSON 数组。模型偶尔会在前后加解释或代码块标记，所以解析时只截取
第一个 "[" 到最后一个 "]" 之间的部分；解析失败就当作"没有值得记的"，记一条警告，不影响对话。
只给博士的话、不给阿米娅的回复，是实测得出的：即使提示词禁止，模型仍会从"记得您对花生过敏"
这样的复述里再抽一遍；更危险的是她一旦说错，错的内容会被记进库里。代价是失去回复里的上下文，
例如她问"明天有什么安排"博士答"去看牙医"，这条会缺日期，可以接受。

reconcile() 用于去重：新记忆和库里某条相似度落在"候选区间"时，由模型判断是同一件事还是两件事。
为什么不能只靠相似度：用真实嵌入标定（scripts/calibrate_memory.py），同义改写落在 0.83 到 0.94，
而"同一话题不同事实"（花生过敏 / 海鲜过敏 0.87，住在上海 / 住在杭州 0.86）落在 0.64 到 0.87，两个区间重叠。
相似度只能筛出候选，真正的判断交给模型：同一件事就合并成一句（保留全部细节，矛盾处以新的为准），
不同的事就保留为两条。直接替换也不行，实测会丢细节。

compress()（定期把零碎记忆合并成更少的几条）尚未实现。
"""

import json
import logging

from amiya.llm.base import LLMClient, Message
from amiya.utils.time import format_for_prompt, now

logger = logging.getLogger(__name__)

KINDS = {"preference", "person", "plan", "event", "fact"}

MERGE_PROMPT = (
    "下面是关于博士的两条记忆，请判断它们是否说的是同一件事。\n"
    "如果是同一件事（措辞不同、补充细节、情况更新都算）：把它们合并成一句完整的话，"
    "保留两句里所有具体信息（时间、数量、名字、细节）；两句矛盾时以第二句（较新）为准；"
    "两句实质相同时就输出信息更完整的那句；不超过 60 字。只输出这一句话，不要引号，不要解释。\n"
    "如果是两件不同的事（例如两种不同的过敏原、两个不同的日程、两个不同的人）：只输出两个字：不同"
)


class MemorySummarizer:

    def __init__(self, llm: LLMClient, prompt: str):
        self.llm = llm
        self.prompt = prompt

    async def extract(self, user_text: str) -> list[dict]:
        """返回 [{"content": 一句话, "kind": 类型, "importance": 0到1}, ...]，没有则返回 []。"""
        messages = [
            Message(role="system", content=self.prompt),
            Message(role="user", content=f"当前时间：{format_for_prompt(now())}\n博士说：{user_text}"),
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

    async def reconcile(self, old: str, new: str) -> str | None:
        """判断新旧两条记忆是否同一件事：是则返回合并后的一句，不是则返回 None。模型输出异常时按"不同"处理，宁可多存一条。"""
        # 带上当前时间，模型才能判断"下周三交报告"和"9月9日交报告"是同一件事
        messages = [
            Message(role="system", content=MERGE_PROMPT),
            Message(role="user", content=f"当前时间：{format_for_prompt(now())}\n旧：{old}\n新：{new}"),
        ]
        response = await self.llm.chat(messages)
        answer = response.message.content.strip().strip("\"'“”。").strip()
        if answer == "不同":
            return None
        if not answer or len(answer) > 120 or "\n" in answer:
            logger.warning("记忆合并的输出异常，按两条不同的记忆处理：%s", answer[:80])
            return None
        return answer

    async def compress(self) -> None:
        """把相似或过时的记忆合并。TODO"""
        raise NotImplementedError
