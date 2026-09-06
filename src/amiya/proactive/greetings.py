"""问候与寒暄生成（骨架）：用 configs/prompts/proactive.md 让模型说一句话。"""

from amiya.llm.base import LLMClient


class GreetingGenerator:

    def __init__(self, llm: LLMClient, prompt: str):
        self.llm = llm
        self.prompt = prompt

    async def generate(self, reason: str, memories: list[str]) -> str:
        """根据触发原因和相关记忆生成一两句主动发言。"""
        raise NotImplementedError("TODO: 填充 prompt 的 {trigger} {now} {memories} -> llm.chat")
