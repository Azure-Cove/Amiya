"""HTTP 接口：状态、对话、语音、记忆、资料、提醒。每个函数就是一个接口，逻辑都很短，复杂的事在各模块里。

所有接口都要令牌（server.py 里统一校验）。WebSocket 事件流在 server.py。字段说明与示例见 docs/API.md。
ApiDeps 是这些接口用到的全部对象，由 main.py 组装好挂在 app.state.deps 上。
"""

import asyncio
import logging
import uuid
from dataclasses import dataclass
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from amiya.agent.runtime import AgentRuntime
from amiya.api.hub import EventHub
from amiya.api.schemas import (ChatRequest, ChatResponse, DocumentInfo, HistoryMessage, MemoryItem, MessageResponse,
                               RememberRequest, ReminderItem, ReminderRequest, SpeakRequest, SpeakResponse,
                               StatusResponse, ToolInfo, TranscribeResponse)
from amiya.audio.asr import SpeechRecognizer
from amiya.audio.tts import GsviTtsClient
from amiya.audio.wavfile import read_wav
from amiya.config import AudioSettings
from amiya.conversation import Conversation
from amiya.memory.summarizer import KINDS
from amiya.tools.builtins.reminders import ReminderBook

logger = logging.getLogger(__name__)
router = APIRouter()


@dataclass
class ApiDeps:
    conversation: Conversation
    runtime: AgentRuntime
    hub: EventHub
    reminders: ReminderBook
    tts: GsviTtsClient
    asr: SpeechRecognizer | None
    audio: AudioSettings
    audio_dir: Path            # 合成出来的 wav 都在这里，/audio/{name} 从这里取
    mode: str                  # cli / voice
    token: str
    confirm_timeout: float
    mcp_manager: object = None


def deps_of(request: Request) -> ApiDeps:
    return request.app.state.deps


async def deny(question: str) -> bool:
    """HTTP 的一问一答没法中途确认，危险操作一律拒绝；要确认请走 WebSocket。"""
    return False


async def transcribe_bytes(deps: ApiDeps, data: bytes) -> str:
    """把一段 wav 字节识别成文字。HTTP 和 WebSocket 都用它。"""
    if deps.asr is None or not deps.asr.model_dir.is_dir():
        raise HTTPException(503, "语音识别模型未安装：python scripts/download_voice_models.py")
    if not data:
        raise HTTPException(400, "请求体为空，应是 16 位 PCM 的 wav 文件内容")
    temp = deps.audio_dir / f"upload_{uuid.uuid4().hex[:8]}.wav"
    temp.write_bytes(data)
    try:
        samples = read_wav(temp, deps.audio.sample_rate)
    except Exception as e:
        raise HTTPException(400, f"无法读取 wav：{e}")
    finally:
        temp.unlink(missing_ok=True)
    if len(samples) < deps.audio.sample_rate * deps.audio.min_speech_ms // 1000:
        return ""
    return await asyncio.to_thread(deps.asr.transcribe, samples)


# ---------- 状态与对话 ----------

@router.get("/status", response_model=StatusResponse)
async def status(request: Request):
    deps = deps_of(request)
    state = deps.runtime.state
    registry = deps.runtime.planner.registry if deps.runtime.planner else None
    return StatusResponse(mode=deps.mode, started_at=state.started_at.isoformat(), turn_count=state.turn_count,
                          busy=state.is_busy, current_task=state.current_task, clients=len(deps.hub.clients),
                          tools=len(registry.names()) if registry else 0)


@router.post("/chat", response_model=ChatResponse)
async def chat(body: ChatRequest, request: Request):
    """一问一答。回复的语音按段合成，URL 列表按顺序播放。"""
    deps = deps_of(request)
    text = body.text.strip()
    if not text:
        raise HTTPException(400, "text 为空")
    urls: list[str] = []

    async def collect(wav_path: Path, _text: str) -> None:
        urls.append(f"/audio/{wav_path.name}")

    reply = await deps.conversation.respond(text, source="api", sink=collect, asker=deny, name="HTTP", speak=body.audio)
    return ChatResponse(reply=reply, audio=urls)


@router.post("/speak", response_model=SpeakResponse)
async def speak(body: SpeakRequest, request: Request):
    """只合成，不经过模型。"""
    deps = deps_of(request)
    if not body.text.strip():
        raise HTTPException(400, "text 为空")
    wav_path = await deps.tts.synthesize(body.text.strip())
    return SpeakResponse(url=f"/audio/{wav_path.name}")


@router.post("/transcribe", response_model=TranscribeResponse)
async def transcribe(request: Request):
    """请求体直接是 wav 文件内容（Content-Type: audio/wav）。"""
    return TranscribeResponse(text=await transcribe_bytes(deps_of(request), await request.body()))


@router.get("/audio/{name}")
async def audio(name: str, request: Request):
    deps = deps_of(request)
    path = deps.audio_dir / name
    if name != Path(name).name or path.suffix.lower() != ".wav" or not path.is_file():   # 不许带路径，只给 wav
        raise HTTPException(404, "没有这个音频")
    return FileResponse(path, media_type="audio/wav")


@router.get("/tools", response_model=list[ToolInfo])
async def tools(request: Request):
    runtime = deps_of(request).runtime
    registry = runtime.planner.registry if runtime.planner else None
    return [ToolInfo(name=n, description=registry.get(n).description, dangerous=registry.get(n).dangerous)
            for n in (registry.names() if registry else [])]


@router.get("/history", response_model=list[HistoryMessage])
async def history(request: Request):
    return [HistoryMessage(role=m.role, content=m.content, tool_calls=[c.name for c in m.tool_calls])
            for m in deps_of(request).runtime.memory.short_term.recent()]


# ---------- 记忆 ----------

def long_term_of(request: Request):
    long_term = deps_of(request).runtime.memory.long_term
    if long_term is None:
        raise HTTPException(404, "长期记忆未启用（configs/memory.yaml 里 long_term.enabled）")
    return long_term


def memory_item(record) -> MemoryItem:
    return MemoryItem(id=record.id, content=record.content, kind=record.kind, importance=record.importance,
                      created_at=record.created_at, use_count=record.use_count)


@router.get("/memory", response_model=list[MemoryItem])
async def memory_list(request: Request, query: str = "", limit: int = 20):
    """带 query 就按语义检索，否则返回最近的几条。"""
    long_term = long_term_of(request)
    records = await long_term.search(query) if query.strip() else long_term.storage.all()[-limit:]
    return [memory_item(r) for r in records]


@router.post("/memory", response_model=MessageResponse)
async def remember(body: RememberRequest, request: Request):
    long_term = long_term_of(request)
    kind = body.kind if body.kind in KINDS else "fact"
    return MessageResponse(message=await long_term.add(body.content, kind, min(max(body.importance, 0.0), 1.0), source="api"))


@router.post("/memory/compact", response_model=MessageResponse)
async def memory_compact(request: Request):
    return MessageResponse(message=await long_term_of(request).compact())


@router.delete("/memory/{memory_id}", response_model=MessageResponse)
async def forget(memory_id: int, request: Request):
    if not await long_term_of(request).forget(memory_id):
        raise HTTPException(404, "没有这个编号")
    return MessageResponse(message=f"已删除记忆 #{memory_id}")


# ---------- 资料库 ----------

def documents_of(request: Request):
    documents = deps_of(request).runtime.memory.documents
    if documents is None:
        raise HTTPException(404, "资料库未启用（configs/memory.yaml 里 documents.enabled）")
    return documents


@router.get("/documents", response_model=list[DocumentInfo])
async def documents(request: Request):
    return [DocumentInfo(source=s, chunks=n) for s, n in documents_of(request).sources()]


@router.post("/documents/sync", response_model=MessageResponse)
async def documents_sync(request: Request):
    return MessageResponse(message=await documents_of(request).sync_folder())


@router.put("/documents/{name}", response_model=MessageResponse)
async def documents_upload(name: str, request: Request):
    """请求体是文件内容（utf-8 文本），存进收件箱并导入。"""
    store = documents_of(request)
    if name != Path(name).name or Path(name).suffix.lower() not in store.settings.extensions:
        raise HTTPException(400, f"文件名不合法或格式不支持，只认 {', '.join(store.settings.extensions)}")
    path = store.folder / name
    path.write_bytes(await request.body())
    return MessageResponse(message=await store.import_file(path))


@router.delete("/documents/{source:path}", response_model=MessageResponse)
async def documents_delete(source: str, request: Request):
    removed = documents_of(request).remove(source)
    if not removed:
        raise HTTPException(404, "没有这个文档")
    return MessageResponse(message=f"已移除 {source}（{removed} 块）")


# ---------- 提醒 ----------

@router.get("/reminders", response_model=list[ReminderItem])
async def reminders(request: Request):
    return [ReminderItem(id=r.id, when=r.when, text=r.text) for r in deps_of(request).reminders.pending()]


@router.post("/reminders", response_model=ReminderItem)
async def reminder_add(body: ReminderRequest, request: Request):
    from datetime import datetime
    try:
        moment = datetime.strptime(body.when.strip(), "%Y-%m-%d %H:%M")
    except ValueError:
        raise HTTPException(400, "when 的格式应为 YYYY-MM-DD HH:MM")
    if not body.text.strip():
        raise HTTPException(400, "text 为空")
    reminder = deps_of(request).reminders.add(moment, body.text)
    return ReminderItem(id=reminder.id, when=reminder.when, text=reminder.text)


@router.delete("/reminders/{reminder_id}", response_model=MessageResponse)
async def reminder_delete(reminder_id: int, request: Request):
    if not deps_of(request).reminders.cancel(reminder_id):
        raise HTTPException(404, "没有这个提醒")
    return MessageResponse(message=f"已取消提醒 #{reminder_id}")
