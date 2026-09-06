"""连接中的客户端与事件广播。事件的种类和字段见 docs/API.md。

一个 Client 对应一条 WebSocket 连接。发送走一个队列 + 一个发送任务（run_sender），
这样 send() 是同步的、不会阻塞对话，而且同一条连接上的事件保持先后顺序。
ask() 是危险操作的确认渠道：发 confirm 事件，等客户端回 confirm_reply（answer()），超时算拒绝。
audio_sink() 给语音流用：合成好一段就推一条 audio 事件，客户端拿 URL 去取 wav 播放。

EventHub 记着所有客户端，publish() 发给每一个；audio_sink() 是"推给所有客户端"（主动开口时用）。
"""

import asyncio
import logging
import uuid
from pathlib import Path

logger = logging.getLogger(__name__)


class Client:

    def __init__(self, websocket, name: str, confirm_timeout: float):
        self.websocket = websocket
        self.name = name
        self.confirm_timeout = confirm_timeout
        self._outgoing: asyncio.Queue[dict] = asyncio.Queue()
        self._confirms: dict[str, asyncio.Future] = {}

    def send(self, event: dict) -> None:
        self._outgoing.put_nowait(event)

    async def run_sender(self) -> None:
        """后台任务：把队列里的事件按顺序发出去。连接断了会在 send_json 里抛异常，由 WebSocket 处理函数收尾。"""
        while True:
            event = await self._outgoing.get()
            await self.websocket.send_json(event)

    async def ask(self, question: str) -> bool:
        confirm_id = uuid.uuid4().hex[:8]
        future: asyncio.Future = asyncio.get_running_loop().create_future()
        self._confirms[confirm_id] = future
        self.send({"type": "confirm", "id": confirm_id, "question": question, "timeout": self.confirm_timeout})
        try:
            return await asyncio.wait_for(future, self.confirm_timeout)
        except asyncio.TimeoutError:
            logger.info("客户端 %s 在 %s 秒内没有回答确认，按拒绝处理", self.name, self.confirm_timeout)
            return False
        finally:
            self._confirms.pop(confirm_id, None)

    def answer(self, confirm_id: str, allow: bool) -> None:
        future = self._confirms.get(confirm_id)
        if future is not None and not future.done():
            future.set_result(allow)

    async def audio_sink(self, wav_path: Path, text: str) -> None:
        self.send({"type": "audio", "url": f"/audio/{wav_path.name}", "text": text})


class EventHub:

    def __init__(self):
        self.clients: set[Client] = set()

    def add(self, client: Client) -> None:
        self.clients.add(client)
        logger.info("客户端接入：%s（共 %d 个）", client.name, len(self.clients))

    def remove(self, client: Client) -> None:
        self.clients.discard(client)
        logger.info("客户端断开：%s（剩 %d 个）", client.name, len(self.clients))

    def publish(self, event: dict) -> None:
        for client in list(self.clients):
            client.send(event)

    async def audio_sink(self, wav_path: Path, text: str) -> None:
        self.publish({"type": "audio", "url": f"/audio/{wav_path.name}", "text": text})
