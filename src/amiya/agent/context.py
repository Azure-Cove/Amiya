"""上下文组装：决定每次发给模型的消息列表长什么样。

顺序固定为：
  1. system：行为约束 + 阿米娅人设 + 当前时间 + 相关的长期记忆（有才加）+ 相关的文档资料（有才加）
  2. 最近的对话历史（短期记忆）
  3. 本次用户输入
记忆和资料用不同的标题分开注入：记忆是关于博士的事实，资料是博士给的原文，不能混。
记忆并进第一条 system 而不是另起一条：硅基流动的接口只接受开头的一条 system 消息，多一条就返回 400。

检索用什么查：博士这句话很短时（"那个怎么弄""然后呢"），单靠它检索几乎查不到东西，
所以把上一句博士的话也拼进查询，让检索跟着话题走。这是"不问也主动搜"的第一层；
第二层在提示词里：注入的内容不够时，模型要先调 recall / search_documents 再回答。
"""

from amiya.config import Prompts
from amiya.llm.base import Message
from amiya.memory.manager import MemoryManager
from amiya.utils.time import format_for_prompt, now


class ContextBuilder:

    def __init__(self, prompts: Prompts, memory: MemoryManager, short_query_chars: int = 10):
        self.prompts = prompts
        self.memory = memory
        self.short_query_chars = short_query_chars    # 博士这句话短于这个字数时，把上一句也拼进检索查询

    async def build(self, user_text: str) -> list[Message]:
        """返回本轮要发给模型的完整消息列表。"""
        system_text = (
            f"{self.prompts.system}\n\n{self.prompts.persona}\n\n"
            f"当前时间：{format_for_prompt(now())}"
        )
        history = self.memory.short_term.recent()
        query = user_text
        if len(user_text) < self.short_query_chars:
            previous = next((m.content for m in reversed(history) if m.role == "user"), "")
            query = f"{previous} {user_text}".strip()

        recalled = await self.memory.recall(query)
        if recalled:
            system_text += "\n\n关于博士的一些记忆：\n" + "\n".join(f"- {item}" for item in recalled)
        passages = await self.memory.recall_documents(query)
        if passages:
            system_text += ("\n\n相关资料（博士导入的文档片段，用来回答问题；只转述要点，不逐字念原文）：\n"
                            + "\n\n".join(passages))

        messages = [Message(role="system", content=system_text)]
        messages.extend(history)
        messages.append(Message(role="user", content=user_text))
        return messages
