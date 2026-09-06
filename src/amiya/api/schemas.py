"""请求与响应模型（骨架）。"""

from pydantic import BaseModel


class ChatRequest(BaseModel):
    text: str


class ChatResponse(BaseModel):
    reply: str
