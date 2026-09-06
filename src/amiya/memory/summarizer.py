"""让模型做的四件记忆相关的判断，都在这里：提取、合并、判过期、写会话摘要。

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

expired() 用于归纳压缩：把所有计划和事件连同当前时间交给模型，它挑出已经过去、以后用不到的编号。
summarize_session() 在退出时把这次对话概括成一两句，下次启动时告诉她"上次聊到哪"。
"""

import json
import logging

from amiya.llm.base import LLMClient, Message
from amiya.memory.storage import MemoryRecord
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

EXPIRE_PROMPT = (
    "下面是关于博士的一些计划和事件，每条前面是编号，括号里是记录日期。请根据当前时间挑出已经过期的：\n"
    "- 计划：所指的日期已经过去 {days} 天以上\n"
    "- 事件：发生的日期已经过去 {days} 天以上，并且只是当时的一件事，没有长期意义\n"
    "不到 {days} 天的一律不算过期，哪怕已经发生。如果一条同时说明了一个现在仍然成立的事实（例如搬家后住在哪、换了什么工作），不算过期。\n"
    "日期不明确的一律不算过期。只输出过期条目的编号组成的 JSON 数组，例如 [3, 7]；没有就输出 []。"
)

SESSION_PROMPT = (
    "下面是博士和阿米娅（你）这次的对话记录。请用一两句话概括这次聊了什么、有没有说好要做但还没做完的事，"
    "不超过 80 字，以“上次”开头，例如：上次聊了周末的出游计划，博士还没定去哪。只输出这一两句，不要引号。"
)


def parse_json_array(text: str) -> list:
    """从模型输出里截取第一个 [ 到最后一个 ] 之间的部分解析成列表；没有或不合法就返回 []。"""
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1 or end < start:
        logger.warning("模型输出里没有 JSON 数组：%s", text[:120])
        return []
    try:
        items = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        logger.warning("模型输出不是合法 JSON：%s", text[:120])
        return []
    return items if isinstance(items, list) else []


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
        facts = []
        for item in parse_json_array(response.message.content):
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

    async def expired(self, records: list[MemoryRecord], days: int) -> list[int]:
        """返回已过期的记忆编号。只认模型给出的、确实在列表里的编号。"""
        listing = "\n".join(f"#{r.id}（{r.created_at[:10]} 记）{r.content}" for r in records)
        messages = [
            Message(role="system", content=EXPIRE_PROMPT.format(days=days)),
            Message(role="user", content=f"当前时间：{format_for_prompt(now())}\n{listing}"),
        ]
        response = await self.llm.chat(messages)
        known = {r.id for r in records}
        return [int(i) for i in parse_json_array(response.message.content) if isinstance(i, int) and i in known]

    async def summarize_session(self, history: list[Message], max_chars: int = 4000) -> str:
        """把这次对话（只看博士和阿米娅说的话，不看工具调用）概括成一两句；对话太短或输出异常返回空串。"""
        lines = [f"{'博士' if m.role == 'user' else '阿米娅'}：{m.content}" for m in history if m.role in ("user", "assistant") and m.content]
        transcript = "\n".join(lines)[-max_chars:]                      # 太长只看结尾
        if len(lines) < 2:
            return ""
        response = await self.llm.chat([Message(role="system", content=SESSION_PROMPT), Message(role="user", content=transcript)])
        summary = response.message.content.strip().strip("\"'“”").strip()
        if not summary or len(summary) > 160 or "\n" in summary:
            logger.warning("会话摘要输出异常，不保存：%s", summary[:80])
            return ""
        return summary
