"""创建 FastAPI 应用：令牌校验、HTTP 路由（routes.py）、WebSocket 事件流、启动 uvicorn。

WebSocket /ws 是和她实时对话的通道，一条连接对应一个 hub.Client：
  客户端 -> 服务端：{"type": "say", "text": "..."}       说一句话（"audio": false 则不合成语音）
                    二进制帧（wav 内容）                   说一段录音，先识别再当作一句话
                    {"type": "confirm_reply", "id", "allow"} 回答危险操作确认
                    {"type": "ping"}
  服务端 -> 客户端：hello / user / text / audio / done / proactive / confirm / transcript / error / pong
每条 say 单独开一个任务去处理，接收循环不停：这样对话进行中还能收到 confirm_reply。
uvicorn 和主循环跑在同一个事件循环里（main.py 用 asyncio.create_task 启动，第四处并发）。
"""

import asyncio
import contextlib
import hmac
import json
import logging

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect

from amiya.api.hub import Client
from amiya.api.routes import ApiDeps, router, transcribe_bytes

logger = logging.getLogger(__name__)


def token_of(headers, query_params) -> str:
    """令牌可以放在请求头 Authorization: Bearer <令牌>，或 URL 参数 ?token=<令牌>（<audio src> 只能用后者）。"""
    header = headers.get("authorization", "")
    if header.lower().startswith("bearer "):
        return header[7:].strip()
    return query_params.get("token", "")


async def require_token(request: Request) -> None:
    token = token_of(request.headers, request.query_params)
    if not token or not hmac.compare_digest(token, request.app.state.deps.token):
        raise HTTPException(401, "令牌不对或没带：请求头 Authorization: Bearer <令牌>，或 ?token=<令牌>")


async def handle_say(deps: ApiDeps, client: Client, text: str, audio: bool) -> None:
    text = text.strip()
    if not text:
        client.send({"type": "error", "message": "text 为空"})
        return
    try:
        await deps.conversation.respond(text, source="api", sink=client.audio_sink, asker=client.ask, name=client.name, speak=audio)
    except Exception as e:
        logger.exception("处理客户端 %s 的输入出错", client.name)
        client.send({"type": "error", "message": f"{type(e).__name__}: {e}"})


async def handle_audio(deps: ApiDeps, client: Client, data: bytes) -> None:
    try:
        text = await transcribe_bytes(deps, data)
    except HTTPException as e:
        client.send({"type": "error", "message": e.detail})
        return
    client.send({"type": "transcript", "text": text})
    if text:
        await handle_say(deps, client, text, True)


async def websocket_endpoint(websocket: WebSocket) -> None:
    deps: ApiDeps = websocket.app.state.deps
    if not hmac.compare_digest(token_of(websocket.headers, websocket.query_params), deps.token):
        await websocket.close(code=1008, reason="令牌不对或没带")
        return
    await websocket.accept()
    client = Client(websocket, websocket.query_params.get("name", "客户端"), deps.confirm_timeout)
    deps.hub.add(client)
    sender = asyncio.create_task(client.run_sender())
    tasks: set[asyncio.Task] = set()          # 正在处理的 say，存起来免得被垃圾回收
    client.send({"type": "hello", "name": client.name, "mode": deps.mode, "busy": deps.runtime.state.is_busy})
    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break
            if message.get("bytes") is not None:
                task = asyncio.create_task(handle_audio(deps, client, message["bytes"]))
            else:
                try:
                    event = json.loads(message.get("text") or "")
                except json.JSONDecodeError:
                    client.send({"type": "error", "message": "不是合法的 JSON"})
                    continue
                kind = event.get("type")
                if kind == "say":
                    task = asyncio.create_task(handle_say(deps, client, str(event.get("text", "")), bool(event.get("audio", True))))
                elif kind == "confirm_reply":
                    client.answer(str(event.get("id", "")), bool(event.get("allow")))
                    continue
                elif kind == "ping":
                    client.send({"type": "pong"})
                    continue
                else:
                    client.send({"type": "error", "message": f"不认识的事件类型：{kind}"})
                    continue
            tasks.add(task)
            task.add_done_callback(tasks.discard)
    except WebSocketDisconnect:
        pass
    finally:
        deps.hub.remove(client)
        sender.cancel()


def create_app(deps: ApiDeps) -> FastAPI:
    app = FastAPI(title="Amiya API", version="0.1", description="接口说明见 docs/API.md；所有接口都要令牌。")
    app.state.deps = deps
    app.include_router(router, dependencies=[Depends(require_token)])
    app.add_api_websocket_route("/ws", websocket_endpoint)

    @app.get("/", include_in_schema=False)
    async def root():
        return {"name": "Amiya", "docs": "/docs", "guide": "docs/API.md"}

    return app


class QuietServer(uvicorn.Server):
    """不接管 Ctrl+C：信号还是交给主循环（命令行 / 语音）处理，退出时由 main.py 置 should_exit。"""

    @contextlib.contextmanager
    def capture_signals(self):
        yield

    def install_signal_handlers(self) -> None:     # 旧版 uvicorn 用的是这个名字
        pass


def start_server(app: FastAPI, host: str, port: int) -> tuple[uvicorn.Server, asyncio.Task]:
    """在当前事件循环里启动 uvicorn，返回 (server, task)。退出时 server.should_exit = True 再等 task。"""
    config = uvicorn.Config(app, host=host, port=port, log_config=None, log_level="warning")
    server = QuietServer(config)
    return server, asyncio.create_task(server.serve())
