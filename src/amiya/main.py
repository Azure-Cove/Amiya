"""程序入口：创建各模块、互相接上、启动主循环。

读代码从这里开始。每个模块在这里只出现一次，想看某个模块就从对应那一行点进去。

启动方式：运行 scripts/launch.py，它会先确保 GSVI 语音服务在跑，再调用这里的 main()。
直接运行本文件也可以（需要 PYTHONPATH=src），但不会自动启动 GSVI。
"""

import asyncio
import hashlib
import logging
import shutil

from amiya.agent.context import ContextBuilder
from amiya.agent.executor import Executor
from amiya.agent.planner import Planner
from amiya.agent.runtime import AgentRuntime
from amiya.agent.state import AgentState
from amiya.audio.asr import SpeechRecognizer
from amiya.audio.pipeline import VoicePipeline
from amiya.audio.player import AudioPlayer
from amiya.audio.push_to_talk import KeyHold, PushToTalkListener
from amiya.audio.recorder import Recorder
from amiya.audio.tts import GsviTtsClient
from amiya.audio.vad import VoiceActivityDetector
from amiya.audio.wake_listener import WakeWordListener
from amiya.audio.wake_word import WakeWordDetector
from amiya.cli import ask_in_terminal, run_cli
from amiya.config import load_settings
from amiya.llm.base import Message
from amiya.llm.siliconflow import SiliconFlowClient
from amiya.mcp.manager import MCPManager
from amiya.memory.documents import DocumentStore
from amiya.memory.long_term import LongTermMemory
from amiya.memory.manager import MemoryManager
from amiya.memory.retrieval import MemoryRetriever
from amiya.memory.short_term import ShortTermMemory
from amiya.memory.storage import MemoryStorage
from amiya.memory.summarizer import MemorySummarizer
from amiya.proactive.engine import ProactiveEngine
from amiya.proactive.greetings import GreetingGenerator
from amiya.proactive.policy import InterruptionPolicy
from amiya.proactive.triggers import TriggerChecker
from amiya.tools.builtins import documents as document_tools
from amiya.tools.builtins import files as file_tools
from amiya.tools.builtins import memory as memory_tools
from amiya.tools.builtins import reminders as reminder_tools
from amiya.tools.builtins import system as system_tools
from amiya.tools.dispatcher import ToolDispatcher
from amiya.tools.permissions import PermissionGuard
from amiya.tools.registry import ToolRegistry
from amiya.utils.logging import setup_logging

logger = logging.getLogger(__name__)


async def main() -> None:
    # 1. 配置与日志
    settings = load_settings()
    setup_logging(settings.project_root / settings.app.log_dir, settings.app.log_level)
    logger.info("Amiya 启动，模式：%s", settings.app.mode)

    # 2. 模型
    llm = SiliconFlowClient(settings.llm, settings.embedding, settings.siliconflow_api_key)

    # 3. 语音输出：GSVI 合成 + 本机播放。data/audio 只放合成出来的临时 wav，每次启动清空
    audio_dir = settings.project_root / settings.app.data_dir / "audio"
    cache_dir = settings.project_root / settings.app.data_dir / "cache"
    models_dir = settings.project_root / settings.audio.models_dir
    for old_wav in audio_dir.glob("*.wav"):
        old_wav.unlink()
    tts = GsviTtsClient(settings.tts, audio_dir)
    player = AudioPlayer()
    pipeline = VoicePipeline(settings.audio, tts, player)

    # 4. 语音输入（只在语音模式下创建）：按住说话，或唤醒词。模型在第一次用到时才加载
    listener = None
    if settings.app.mode == "voice":
        recorder = Recorder(settings.audio)
        asr = SpeechRecognizer(settings.audio, models_dir)
        if settings.audio.listen_mode == "wake":
            ack_wav = None
            if settings.audio.ack_text:
                # "我在"这句应答用得频繁，合成一次缓存在 data/cache（data/audio 每次启动会清空）；文件名带文本的哈希
                ack_wav = cache_dir / f"ack_{hashlib.md5(settings.audio.ack_text.encode()).hexdigest()[:8]}.wav"
                if not ack_wav.exists():
                    shutil.copyfile(await tts.synthesize(settings.audio.ack_text), ack_wav)
            listener = WakeWordListener(
                settings.audio, recorder, WakeWordDetector(settings.audio, models_dir),
                VoiceActivityDetector(settings.audio, models_dir), asr, player, ack_wav, speak=pipeline.speak,
            )
        else:
            listener = PushToTalkListener(settings.audio, recorder, asr, KeyHold(settings.audio.push_to_talk_key))

    # 5. 记忆：短期（内存里的最近几轮）+ 长期（SQLite 存、向量找、模型提取）+ 文档资料库
    short_term = ShortTermMemory(settings.memory.short_term.max_turns, settings.memory.short_term.max_tool_result_chars)
    long_term = None
    storage = None
    if settings.memory.long_term.enabled:
        storage = MemoryStorage(settings.project_root / settings.memory.db_path)
        retriever = MemoryRetriever(llm, storage, settings.memory.long_term)
        summarizer = MemorySummarizer(llm, settings.prompts.memory)
        long_term = LongTermMemory(settings.memory.long_term, storage, retriever, summarizer)
    documents = None
    if settings.memory.documents.enabled:
        documents = DocumentStore(
            llm, settings.memory.documents,
            db_path=settings.project_root / settings.memory.documents.db_path,
            folder=settings.project_root / settings.memory.documents.folder,
        )
        logger.info(await documents.sync_folder())     # 收件箱里新放的文件在这里导入，首次可能要等一会儿
    memory = MemoryManager(short_term, long_term, documents)

    # 6. 工具：注册中心 -> 内置工具 -> MCP 工具 -> 权限判定 -> 分发器（所有调用的唯一出入口）
    registry = ToolRegistry()
    system_tools.register(registry)
    file_tools.register(
        registry,
        workspace=settings.project_root / settings.tools.workspace_dir,
        trash=settings.project_root / settings.tools.trash_dir,
    )
    if long_term is not None:
        memory_tools.register(registry, long_term)
    if documents is not None:
        document_tools.register(registry, documents)
    reminders = reminder_tools.ReminderBook(settings.project_root / settings.proactive.reminders_file)
    reminder_tools.register(registry, reminders)
    # 外部 MCP 服务器的工具也注册进同一个 registry，模型分不出谁是本地谁是远程
    mcp_manager = MCPManager(settings.mcp_servers, registry)
    await mcp_manager.start()
    # 危险操作的确认渠道：唤醒词模式由她开口问、再听博士回答；其余情况都在终端问一句
    asker = listener.ask_by_voice if isinstance(listener, WakeWordListener) else ask_in_terminal
    permissions = PermissionGuard(asker=asker, auto_allow=settings.tools.auto_allow, deny=settings.tools.deny)
    dispatcher = ToolDispatcher(registry, permissions, settings.tools.timeout_seconds, settings.tools.max_result_chars)
    logger.info("已注册 %d 个工具：%s", len(registry.names()), ", ".join(registry.names()))

    # 7. Agent
    state = AgentState()
    context = ContextBuilder(settings.prompts, memory)
    runtime = AgentRuntime(
        llm=llm, memory=memory, context=context, state=state,
        planner=Planner(registry, settings.tools.deny),
        executor=Executor(dispatcher),
        max_rounds=settings.tools.max_rounds,
    )

    # 8. 主动行为：项目里第三处并发。引擎在后台每隔几十秒看一眼有没有到点的提醒、该说的问候，
    #    要说时通过 say() 打印、播放并记进短期记忆；说话锁保证它不会和正在念的回答撞在一起
    async def say(text: str) -> None:
        print(f"\n阿米娅> {text}")
        if listener is None:
            print("博士> ", end="", flush=True)          # 命令行里把提示符补回来
        if listener is not None or settings.app.speak_replies:
            await pipeline.speak(text)
        memory.short_term.add_turn([Message(role="assistant", content=text)])

    proactive_task = None
    if settings.proactive.enabled:
        state_file = settings.project_root / settings.proactive.state_file
        engine = ProactiveEngine(
            settings.proactive,
            TriggerChecker(settings.proactive, reminders, state_file),
            InterruptionPolicy(settings.proactive, state, state_file),
            GreetingGenerator(llm, settings.prompts, memory),
            say,
        )
        proactive_task = asyncio.create_task(engine.run_forever())

    # TODO API 服务：asyncio.create_task(uvicorn.Server(...).serve())

    # 9. 主循环
    try:
        if listener is not None:
            await pipeline.run_forever(runtime, listener)
        else:
            await run_cli(runtime, pipeline, settings, mcp_manager, reminders)
    finally:
        if proactive_task is not None:
            proactive_task.cancel()
        # 退出前的记忆收尾：等后台提取写完，写"这次聊到哪"的会话摘要，轮数够多就顺便归纳压缩（要几秒到几十秒）
        if long_term is not None and runtime.state.turn_count:
            print("正在整理记忆…", flush=True)
            for note in await memory.end_session(runtime.state.turn_count):
                print(note)
        await memory.wait_background()      # 让还在后台跑的记忆提取写完
        await mcp_manager.stop()
        if storage is not None:
            storage.close()
        if documents is not None:
            documents.close()
        await llm.close()
        await tts.close()
        logger.info("Amiya 已退出")


if __name__ == "__main__":
    asyncio.run(main())
