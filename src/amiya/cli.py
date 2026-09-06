"""命令行交互：读一行 -> 交给 Agent -> 文字边生成边打印，同时边合成边播放。

以 / 开头的是命令，其余都当作对话内容。
这里还提供命令行模式下"危险操作确认"的方式：在终端问一句。
"""

import asyncio

from amiya.agent.runtime import AgentRuntime
from amiya.audio.pipeline import VoicePipeline
from amiya.config import Settings

HELP = """命令：
  /help     显示本帮助
  /status   查看 Agent 状态
  /tools    查看已注册的工具
  /memory   查看短期记忆（长期记忆实现后会一并显示）
  /clear    清空短期记忆
  /exit     退出"""


async def ask_in_terminal(question: str) -> bool:
    """危险操作的确认渠道：在终端问一句，回答 y / yes / 是 才算同意，其它一律当作拒绝。"""
    answer = await asyncio.to_thread(input, f"\n{question} [y/N] ")
    return answer.strip().lower() in ("y", "yes", "是", "好", "可以")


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
        if text == "/tools":
            registry = runtime.planner.registry if runtime.planner else None
            for name in (registry.names() if registry else []):
                tool = registry.get(name)
                print(f"  {'[需确认] ' if tool.dangerous else ''}{name}：{tool.description}")
            continue
        if text == "/memory":
            for m in runtime.memory.short_term.recent():
                calls = f" -> 调用 {', '.join(c.name for c in m.tool_calls)}" if m.tool_calls else ""
                print(f"[{m.role}] {m.content}{calls}")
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
