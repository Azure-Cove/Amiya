"""GSVI（GPT-SoVITS 推理服务）客户端：文字 -> 阿米娅语音 wav 文件。

实际调用过程（已用 192.168.1.99:8000 验证）：
  1. POST /infer_single，JSON 里给模型名、情感、文本、语言
  2. 服务返回 {"msg": "合成成功", "audio_url": "http://0.0.0.0:8000/outputs/xxx.wav"}
     注意 audio_url 的主机是服务端自己看到的 0.0.0.0，必须替换成我们配置的 base_url
  3. GET base_url + /outputs/xxx.wav 下载 wav，保存到 data/audio/
接口细节见 docs/GPT-SOVITS.md。
"""

import logging
from pathlib import Path
from urllib.parse import urlparse

import httpx

from amiya.config import TTSSettings

logger = logging.getLogger(__name__)


class GsviTtsClient:

    def __init__(self, tts: TTSSettings, output_dir: Path):
        self.tts = tts
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._http = httpx.AsyncClient(base_url=tts.base_url, timeout=tts.timeout_seconds)

    async def synthesize(self, text: str, emotion: str | None = None) -> Path:
        """把 text 合成为语音，返回本地 wav 文件路径。emotion 不传则用配置里的默认情感。"""
        payload = {
            "version": self.tts.version,
            "model_name": self.tts.model_name,
            "emotion": emotion or self.tts.default_emotion,
            "text": text,
            "text_lang": self.tts.text_lang,
            "prompt_text_lang": self.tts.prompt_text_lang,
            "speed_facter": self.tts.speed,      # 字段名按服务端原样保留（它就是这么拼的）
            "media_type": self.tts.media_type,
            "parallel_infer": self.tts.parallel_infer,   # 速度参数，见 models.yaml 里的说明
            "sample_steps": self.tts.sample_steps,
        }
        response = await self._http.post("/infer_single", json=payload)
        response.raise_for_status()
        data = response.json()
        if "audio_url" not in data:
            raise RuntimeError(f"TTS 合成失败：{data}")

        # 只取路径部分（/outputs/xxx.wav），主机用我们自己的 base_url
        audio_path = urlparse(data["audio_url"]).path
        download = await self._http.get(audio_path)
        download.raise_for_status()

        local_file = self.output_dir / Path(audio_path).name
        local_file.write_bytes(download.content)
        logger.debug("TTS 合成完成：%s（%d 字节）", local_file.name, len(download.content))
        return local_file

    async def close(self) -> None:
        await self._http.aclose()
