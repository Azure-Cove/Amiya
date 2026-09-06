"""真实调用硅基流动（需要 .env 里有 key，没有则跳过）。用来确认模型名和参数都对。"""

import asyncio
import os
from pathlib import Path

import pytest

from amiya.config import PROJECT_ROOT, load_settings
from amiya.llm.base import Message
from amiya.llm.siliconflow import SiliconFlowClient

HAS_KEY = bool(os.environ.get("SILICONFLOW_API_KEY")) or (PROJECT_ROOT / ".env").exists()


@pytest.mark.skipif(not HAS_KEY, reason="没有 API key")
def test_real_chat_and_embed():
    settings = load_settings()
    client = SiliconFlowClient(settings.llm, settings.embedding, settings.siliconflow_api_key)

    async def go():
        try:
            response = await client.chat([Message(role="user", content="用一句话介绍你自己")])
            vectors = await client.embed(["你好", "再见"])
            return response, vectors
        finally:
            await client.close()

    response, vectors = asyncio.run(go())
    assert response.message.content
    assert len(vectors) == 2 and len(vectors[0]) > 100
