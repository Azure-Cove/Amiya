"""短期记忆：当前会话最近几轮的对话，只放在内存里，程序退出就没了。

一"轮"= 博士的一句话 + 阿米娅这一轮产生的全部消息（可能包含工具调用和工具结果）。
按轮保存而不是按条保存，有两个原因：
  1. 超出 max_turns 时整轮丢弃，不会把某一轮的工具调用和结果拆散（拆散会让模型接口报错）
  2. 模型下一轮能看到"上次是通过调用工具完成的"，而不是"说了几句话事情就做成了"。
     后者会教坏模型：它会开始只叙述、不调用（实测出现过）。
工具结果可能很长，存进记忆前截到 max_tool_result_chars，够模型回忆发生过什么就行。
"""

from amiya.llm.base import Message


class ShortTermMemory:

    def __init__(self, max_turns: int, max_tool_result_chars: int = 500):
        self.max_turns = max_turns
        self.max_tool_result_chars = max_tool_result_chars
        self._turns: list[list[Message]] = []

    def add_turn(self, messages: list[Message]) -> None:
        """追加一轮对话的全部消息，并把超出上限的最早几轮丢掉。"""
        stored = []
        for m in messages:
            if m.role == "tool" and len(m.content) > self.max_tool_result_chars:
                m = Message(role="tool", content=m.content[:self.max_tool_result_chars] + "…（记忆中已截断）",
                            tool_call_id=m.tool_call_id)
            stored.append(m)
        self._turns.append(stored)
        if len(self._turns) > self.max_turns:
            self._turns = self._turns[-self.max_turns:]

    def recent(self) -> list[Message]:
        """返回当前保留的全部历史，按时间顺序摊平成一个列表（副本）。"""
        return [m for turn in self._turns for m in turn]

    def clear(self) -> None:
        self._turns.clear()
