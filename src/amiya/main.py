"""程序入口：创建各模块、互相接上、启动主循环。

读代码从这里开始。每个模块在这里只出现一次，想看某个模块就从对应那一行点进去。

启动方式（项目根目录）：
    set PYTHONPATH=src && python -m amiya.main      Windows
    PYTHONPATH=src python -m amiya.main             macOS / Linux
或直接运行 scripts/start.bat / scripts/start.sh。
"""

import asyncio
import logging

from amiya.agent.context import ContextBuilder
from amiya.agent.runtime import AgentRuntime
from amiya.agent.state import AgentState
from amiya.audio.asr import SpeechRecognizer
from amiya.audio.pipeline import VoicePipeline
from amiya.audio.player import AudioPlayer
from amiya.audio.recorder import Recorder
from amiya.audio.tts import GsviTtsClient
from amiya.audio.vad import VoiceActivityDetector
from amiya.audio.wake_word import WakeWordDetector
from amiya.cli import run_cli
from amiya.config import load_settings
from amiya.llm.siliconflow import SiliconFlowClient
from amiya.memory.manager import MemoryManager
from amiya.memory.short_term import ShortTermMemory
from amiya.utils.logging import setup_logging

logger = logging.getLogger(__name__)


async def main() -> None:
    # 1. 配置与日志
    settings = load_settings()
    setup_logging(settings.project_root / settings.app.log_dir, settings.app.log_level)
    logger.info("Amiya 启动，模式：%s", settings.app.mode)

    # 2. 模型
    llm = SiliconFlowClient(settings.llm, settings.embedding, settings.siliconflow_api_key)

    # 3. 语音输出（可用）与语音输入（接口，待你实现）
    tts = GsviTtsClient(settings.tts, settings.project_root / settings.app.data_dir / "audio")
    player = AudioPlayer()
    pipeline = VoicePipeline(
        audio=settings.audio,
        recorder=Recorder(settings.audio),
        wake_word=WakeWordDetector(settings.audio),
        vad=VoiceActivityDetector(settings.audio),
        asr=SpeechRecognizer(settings.audio),
        tts=tts,
        player=player,
    )

    # 4. 记忆（目前只有短期；长期记忆实现后在这里传入 LongTermMemory）
    memory = MemoryManager(short_term=ShortTermMemory(settings.memory.short_term.max_turns))

    # 5. Agent
    state = AgentState()
    context = ContextBuilder(settings.prompts, memory)
    runtime = AgentRuntime(llm=llm, memory=memory, context=context, state=state)

    # TODO 工具与 MCP：ToolRegistry -> builtins.*.register -> MCPManager.start -> Planner/Executor 接入 runtime
    # TODO 主动行为：engine = ProactiveEngine(...); asyncio.create_task(engine.run_forever())
    # TODO API 服务：asyncio.create_task(uvicorn.Server(...).serve())

    # 6. 主循环
    try:
        if settings.app.mode == "voice":
            await pipeline.run_forever(runtime)
        else:
            await run_cli(runtime, pipeline, settings)
    finally:
        await llm.close()
        await tts.close()
        logger.info("Amiya 已退出")


if __name__ == "__main__":
    asyncio.run(main())
