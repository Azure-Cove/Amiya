"""命令行交互：读一行 -> 交给 Agent -> 文字边生成边打印，同时边合成边播放。

以 / 开头的是命令，其余都当作对话内容。
"""

import asyncio

from amiya.agent.runtime import AgentRuntime
from amiya.audio.pipeline import VoicePipeline
from amiya.config import Settings

HELP = """命令：
  /help     显示本帮助
  /status   查看 Agent 状态
  /memory   查看短期记忆（长期记忆实现后会一并显示）
  /clear    清空短期记忆
  /exit     退出"""


async def run_cli(runtime: AgentRuntime, pipeline: VoicePipeline, settings: Settings) -> None:
    print("阿米娅已就绪。直接输入文字对话，/help 查看命令。")
    while True:
        # input() 会阻塞等待键盘，放到线程里，避免卡住事件循环
        try:
            text = await asyncio.to_thread(input, "博士> ")
        except (EOFError, KeyboardInterrupt):
            break
        text = text.strip()
        if not text:
            continue

        if text in ("/exit", "/quit"):
            break
        if text == "/help":
            print(HELP)
            continue
        if text == "/status":
            print(runtime.state.describe())
            continue
        if text == "/memory":
            for m in runtime.memory.short_term.recent():
                print(f"[{m.role}] {m.content}")
            continue
        if text == "/clear":
            runtime.memory.short_term.clear()
            print("短期记忆已清空。")
            continue
        if text.startswith("/"):
            print(f"未知命令：{text}，/help 查看可用命令。")
            continue

        # 模型每出几个字：立刻打印，并喂给语音流（语音流在后台合成、播放）
        speaker = pipeline.start_speaking() if settings.app.speak_replies else None
        print("阿米娅> ", end="", flush=True)
        try:
            async for piece in runtime.handle_input(text):
                print(piece, end="", flush=True)
                if speaker is not None:
                    speaker.feed(piece)
            print()
            if speaker is not None:
                await speaker.finish()
        except Exception as e:          # 模型或语音出错都不应该中断对话
            print(f"\n（出错了：{e}）")

    print("再见，博士。")
