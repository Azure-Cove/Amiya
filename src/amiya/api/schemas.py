"""HTTP 接口的请求与响应结构。字段含义见 docs/API.md。"""

from pydantic import BaseModel


class ChatRequest(BaseModel):
    text: str
    audio: bool = True          # False 则只要文字，不合成语音


class ChatResponse(BaseModel):
    reply: str
    audio: list[str]            # 回复各段语音的 URL，按顺序播放；没开语音时为空


class SpeakRequest(BaseModel):
    text: str


class SpeakResponse(BaseModel):
    url: str


class TranscribeResponse(BaseModel):
    text: str                   # 识别不出内容时为空字符串


class StatusResponse(BaseModel):
    mode: str
    started_at: str
    turn_count: int
    busy: bool
    current_task: str | None
    clients: int                # 连着的 WebSocket 客户端数
    tools: int


class ToolInfo(BaseModel):
    name: str
    description: str
    dangerous: bool


class HistoryMessage(BaseModel):
    role: str
    content: str
    tool_calls: list[str] = []  # 这条 assistant 消息调用了哪些工具


class MemoryItem(BaseModel):
    id: int
    content: str
    kind: str
    importance: float
    created_at: str
    use_count: int


class RememberRequest(BaseModel):
    content: str
    kind: str = "fact"
    importance: float = 0.7


class DocumentInfo(BaseModel):
    source: str
    chunks: int


class ReminderItem(BaseModel):
    id: int
    when: str
    text: str


class ReminderRequest(BaseModel):
    when: str                   # "YYYY-MM-DD HH:MM"
    text: str


class MessageResponse(BaseModel):
    message: str
