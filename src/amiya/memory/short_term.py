"""短期记忆：当前会话最近的对话历史，只放在内存里，程序退出就没了。

保存的是 Message 列表，可以直接拼进发给模型的上下文。
超过 max_turns 轮时丢掉最早的。
"""

from amiya.llm.base import Message


class ShortTermMemory:

    def __init__(self, max_turns: int):
        self.max_turns = max_turns
        self._messages: list[Message] = []

    def add(self, message: Message) -> None:
        """追加一条消息，并把超出上限的最早消息删掉。"""
        self._messages.append(message)
        max_messages = self.max_turns * 2   # 一轮 = 用户一条 + 阿米娅一条
        if len(self._messages) > max_messages:
            self._messages = self._messages[-max_messages:]

    def recent(self) -> list[Message]:
        """返回当前保留的全部历史（副本）。"""
        return list(self._messages)

    def clear(self) -> None:
        self._messages.clear()
