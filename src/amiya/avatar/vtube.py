"""VTube Studio 客户端：通过它的公开插件接口（WebSocket，默认 ws://127.0.0.1:8001）驱动 Live2D 模型。

接口协议很简单，每条消息都是这样的 JSON：
    {"apiName": "VTubeStudioPublicAPI", "apiVersion": "1.0", "requestID": "任意字符串",
     "messageType": "XxxRequest", "data": {...}}
服务端回一条 messageType 为 XxxResponse 的消息（出错时是 APIError）。
第一次连接要申请令牌（VTube Studio 会弹窗让你点允许），令牌存到 data/state/vtube_token.json，以后直接用。
协议全文：https://github.com/DenchiSoft/VTubeStudio

我们用到的几种请求：
    InjectParameterDataRequest   注入"输入参数"（MouthOpen 等，就是面部捕捉那一套的名字），模型的参数映射会把它接到 Live2D 参数上。
                                 注入值大约一秒后失效，所以口型要每帧持续发；faceFound 为真表示"当作有人在镜头前"
    ExpressionActivationRequest  开关一个表情（模型目录里的 .exp3.json）
    HotkeyTriggerRequest         触发模型里配置的快捷键（表情、动作、切换道具都可以做成快捷键）
口型 lipsync()：读 wav，每 1/30 秒算一次音量（均方根），归一化后注入 MouthOpen；和本机播放同时进行，靠时间轴对齐。
"""

import asyncio
import json
import logging
import uuid
import wave
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

PLUGIN_NAME = "Amiya"
PLUGIN_DEVELOPER = "Azure-Cove"
FRAME_SECONDS = 1 / 30


class VTubeStudio:

    def __init__(self, host: str = "127.0.0.1", port: int = 8001, token_file: Path | None = None):
        self.url = f"ws://{host}:{port}"
        self.token_file = token_file
        self._ws = None
        self._lock = asyncio.Lock()      # 一次一个请求，回复才能对上号

    async def connect(self) -> None:
        """连上并完成鉴权。VTube Studio 没开或没打开 API 时会在这里报错。"""
        import websockets
        self._ws = await websockets.connect(self.url, open_timeout=5)
        token = json.loads(self.token_file.read_text(encoding="utf-8")).get("token", "") if self.token_file and self.token_file.exists() else ""
        if not token:
            print("VTube Studio 里会弹出一个授权窗口，请点“允许”…", flush=True)
            reply = await self.request("AuthenticationTokenRequest", {"pluginName": PLUGIN_NAME, "pluginDeveloper": PLUGIN_DEVELOPER})
            token = reply["authenticationToken"]
            if self.token_file:
                self.token_file.parent.mkdir(parents=True, exist_ok=True)
                self.token_file.write_text(json.dumps({"token": token}), encoding="utf-8")
        reply = await self.request("AuthenticationRequest",
                                   {"pluginName": PLUGIN_NAME, "pluginDeveloper": PLUGIN_DEVELOPER, "authenticationToken": token})
        if not reply.get("authenticated"):
            if self.token_file and self.token_file.exists():
                self.token_file.unlink()          # 令牌作废了（比如在 VTube Studio 里撤销过），下次重新申请
            raise RuntimeError(f"VTube Studio 拒绝了鉴权：{reply.get('reason')}")
        logger.info("已连接 VTube Studio %s", self.url)

    async def close(self) -> None:
        if self._ws is not None:
            await self._ws.close()
            self._ws = None

    async def request(self, message_type: str, data: dict | None = None) -> dict:
        """发一条请求，返回回复里的 data；服务端报错时抛 RuntimeError。"""
        message = {"apiName": "VTubeStudioPublicAPI", "apiVersion": "1.0", "requestID": uuid.uuid4().hex[:8],
                   "messageType": message_type, "data": data or {}}
        async with self._lock:
            await self._ws.send(json.dumps(message))
            reply = json.loads(await self._ws.recv())
        if reply.get("messageType") == "APIError":
            raise RuntimeError(f"VTube Studio 返回错误 {reply['data'].get('errorID')}：{reply['data'].get('message')}")
        return reply.get("data", {})

    # ---- 查询 ----

    async def model_name(self) -> str:
        data = await self.request("CurrentModelRequest")
        return data.get("modelName", "") if data.get("modelLoaded") else ""

    async def expressions(self) -> list[dict]:
        """当前模型的表情：[{"name", "file", "active"}, ...]"""
        data = await self.request("ExpressionStateRequest", {"details": False})
        return [{"name": e["name"], "file": e["file"], "active": e["active"]} for e in data.get("expressions", [])]

    async def hotkeys(self) -> list[dict]:
        """当前模型的快捷键：[{"name", "type", "id"}, ...]"""
        data = await self.request("HotkeysInCurrentModelRequest")
        return [{"name": h["name"], "type": h["type"], "id": h["hotkeyID"]} for h in data.get("availableHotkeys", [])]

    # ---- 控制 ----

    async def set_expression(self, expression_file: str, active: bool = True) -> None:
        await self.request("ExpressionActivationRequest", {"expressionFile": expression_file, "active": active})

    async def trigger_hotkey(self, hotkey_id: str) -> None:
        await self.request("HotkeyTriggerRequest", {"hotkeyID": hotkey_id})

    async def set_parameters(self, values: dict[str, float]) -> None:
        """注入输入参数，例如 {"MouthOpen": 0.8}。值大约一秒后失效，要持续发。"""
        await self.request("InjectParameterDataRequest", {
            "faceFound": True, "mode": "set",
            "parameterValues": [{"id": name, "value": float(value), "weight": 1.0} for name, value in values.items()],
        })

    async def lipsync(self, wav_path: Path, gain: float = 1.5) -> None:
        """按 wav 的音量包络驱动 MouthOpen，与播放同时调用（asyncio.gather）。gain 越大嘴张得越大。"""
        with wave.open(str(wav_path), "rb") as w:
            rate, channels = w.getframerate(), w.getnchannels()
            samples = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).reshape(-1, channels)[:, 0].astype(np.float32)
        window = max(int(rate * FRAME_SECONDS), 1)
        loudness = [float(np.sqrt(np.mean(samples[i:i + window] ** 2))) for i in range(0, len(samples), window)]
        peak = max(loudness) or 1.0
        started = asyncio.get_running_loop().time()
        for index, value in enumerate(loudness):
            await self.set_parameters({"MouthOpen": min(value / peak * gain, 1.0)})
            due = started + (index + 1) * FRAME_SECONDS              # 按时间轴走，不让请求耗时累积成延迟
            await asyncio.sleep(max(due - asyncio.get_running_loop().time(), 0))
        await self.set_parameters({"MouthOpen": 0.0})
