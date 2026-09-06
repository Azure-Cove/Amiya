"""上下文组装：决定每次发给模型的消息列表长什么样。

顺序固定为：
  1. system：行为约束 + 阿米娅人设 + 当前时间 + 从长期记忆检索到的相关内容（有才加）
  2. 最近的对话历史（短期记忆）
  3. 本次用户输入
记忆并进第一条 system 而不是另起一条：硅基流动的接口只接受开头的一条 system 消息，多一条就返回 400。
"""

from amiya.config import Prompts
from amiya.llm.base import Message
from amiya.memory.manager import MemoryManager
from amiya.utils.time import format_for_prompt, now


class ContextBuilder:

    def __init__(self, prompts: Prompts, memory: MemoryManager):
        self.prompts = prompts
        self.memory = memory

    async def build(self, user_text: str) -> list[Message]:
        """返回本轮要发给模型的完整消息列表。"""
        system_text = (
            f"{self.prompts.system}\n\n{self.prompts.persona}\n\n"
            f"当前时间：{format_for_prompt(now())}"
        )
        recalled = await self.memory.recall(user_text)
        if recalled:
            system_text += "\n\n关于博士的一些记忆：\n" + "\n".join(f"- {item}" for item in recalled)

        messages = [Message(role="system", content=system_text)]
        messages.extend(self.memory.short_term.recent())
        messages.append(Message(role="user", content=user_text))
        return messages
