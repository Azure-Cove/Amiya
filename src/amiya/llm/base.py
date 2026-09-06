"""模型客户端的统一接口和消息数据结构。

Agent 的其他部分只依赖这个文件里的类型，不关心背后是硅基流动还是别的服务。
以后要换模型服务，只需要新写一个实现 LLMClient 的类。
"""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field


@dataclass
class ToolCall:
    """模型要求调用某个工具。"""
    id: str            # 服务端分配的调用 id，回传工具结果时要带上
    name: str          # 工具名
    arguments: dict    # 参数，已从 JSON 字符串解析成 dict


@dataclass
class Message:
    """一条对话消息。role 取值：system / user / assistant / tool。"""
    role: str
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)  # 仅 assistant 消息可能有
    tool_call_id: str | None = None                          # 仅 tool 消息需要：对应哪次调用


@dataclass
class ChatResponse:
    """一次对话调用的结果。"""
    message: Message          # 模型的回复（可能包含 tool_calls）
    usage: dict               # token 用量，原样保留，便于观察成本
    finish_reason: str = ""   # stop / tool_calls / length 等


class LLMClient(ABC):
    """所有模型客户端都要实现的能力：对话（整段 / 流式）、文本嵌入。"""

    @abstractmethod
    async def chat(self, messages: list[Message], tools: list[dict] | None = None) -> ChatResponse:
        """发送一组消息，等模型生成完，一次拿到完整回复。tools 是 OpenAI 格式的工具描述列表，可为空。
        适合需要看 tool_calls 的场合（工具调用回合）。"""

    @abstractmethod
    def chat_stream(
        self, messages: list[Message], tools: list[dict] | None = None,
    ) -> AsyncIterator[tuple[str, str | list[ToolCall]]]:
        """流式对话。每次产出一个 (kind, value)：
             ("text", "几个字")               模型生成的文字片段，来一点给一点
             ("tool_calls", [ToolCall, ...])  模型决定调用工具，在流结束时一次给出
        用法：async for kind, value in client.chat_stream(messages, tools): ...
        文字一边出来一边可以送去合成语音；工具调用则交给 Agent 执行后再调一次。"""

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """把若干段文本转成向量，顺序与输入一致。"""

    @abstractmethod
    async def close(self) -> None:
        """释放网络连接。程序退出前调用。"""
