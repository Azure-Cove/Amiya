"""命令行交互：读一行 -> 交给 Agent -> 文字边生成边打印，同时边合成边播放。

以 / 开头的是命令，其余都当作对话内容。
这里还提供命令行模式下"危险操作确认"的方式：在终端问一句。
"""

import asyncio
from pathlib import Path

from amiya.agent.runtime import AgentRuntime
from amiya.audio.pipeline import VoicePipeline
from amiya.config import Settings

HELP = """命令：
  /help                  显示本帮助
  /status                查看 Agent 状态
  /tools                 查看已注册的工具
  /mcp                   查看 MCP 服务器的连接状态
  /history               查看本次会话的短期记忆
  /clear                 清空短期记忆
  /memory                查看长期记忆（最近 20 条）
  /memory search 关键词   按语义检索长期记忆
  /memory delete 编号     删除一条长期记忆
  /memory compact        立刻做一次归纳压缩（删过期的计划和事件、合并相似记忆；退出时也会自动做）
  /docs                  查看资料库里的文档
  /docs sync             同步收件箱 data/documents/（启动时也会自动做）
  /docs delete 文件名     从资料库移除一个文档
  /import 文件路径        导入收件箱之外的一个文本文件
  /reminders             查看待办的提醒
  /exit                  退出"""


async def ask_in_terminal(question: str) -> bool:
    """危险操作的确认渠道：在终端问一句，回答 y / yes / 是 才算同意，其它一律当作拒绝。"""
    answer = await asyncio.to_thread(input, f"\n{question} [y/N] ")
    return answer.strip().lower() in ("y", "yes", "是", "好", "可以")


async def run_cli(runtime: AgentRuntime, pipeline: VoicePipeline, settings: Settings, mcp_manager=None, reminders=None) -> None:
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
        if text == "/mcp":
            print("\n".join(mcp_manager.status()) if mcp_manager else "  （未接入 MCP）")
            continue
        if text == "/history":
            for m in runtime.memory.short_term.recent():
                calls = f" -> 调用 {', '.join(c.name for c in m.tool_calls)}" if m.tool_calls else ""
                print(f"[{m.role}] {m.content}{calls}")
            continue
        if text == "/clear":
            runtime.memory.short_term.clear()
            print("短期记忆已清空。")
            continue
        if text.startswith("/memory"):
            long_term = runtime.memory.long_term
            parts = text.split(maxsplit=2)
            if long_term is None:
                print("长期记忆未启用（configs/memory.yaml 里 long_term.enabled）。")
            elif len(parts) == 1:
                records = long_term.storage.all()[-20:]
                print(f"共 {len(long_term.storage.all())} 条，最近 {len(records)} 条：")
                for r in records:
                    print(f"  #{r.id} [{r.kind} {r.importance:.1f} {r.source}] {r.content}  （用过 {r.use_count} 次）")
            elif parts[1] == "search" and len(parts) == 3:
                for r in await long_term.search(parts[2]):
                    print(f"  #{r.id} [{r.kind}] {r.content}")
            elif parts[1] == "delete" and len(parts) == 3 and parts[2].isdigit():
                print("已删除。" if await long_term.forget(int(parts[2])) else "没有这个编号。")
            elif parts[1] == "compact":
                print(await long_term.compact())
            else:
                print("用法：/memory、/memory search 关键词、/memory delete 编号、/memory compact")
            continue
        if text.startswith("/docs") or text.startswith("/import"):
            documents = runtime.memory.documents
            parts = text.split(maxsplit=2)
            if documents is None:
                print("资料库未启用（configs/memory.yaml 里 documents.enabled）。")
            elif parts[0] == "/import":
                print(await documents.import_file(Path(parts[1])) if len(parts) >= 2 else "用法：/import 文件路径")
            elif len(parts) == 1:
                sources = documents.sources()
                print(f"资料库里有 {len(sources)} 个文档：" if sources else "资料库是空的，把 txt / md 放进 data/documents/ 再 /docs sync。")
                for source, count in sources:
                    print(f"  {source}（{count} 块）")
            elif parts[1] == "sync":
                print(await documents.sync_folder())
            elif parts[1] == "delete" and len(parts) == 3:
                removed = documents.remove(parts[2])
                print(f"已移除 {parts[2]}（{removed} 块）" if removed else "没有这个文档，用 /docs 看名字。")
            else:
                print("用法：/docs、/docs sync、/docs delete 文件名、/import 文件路径")
            continue
        if text == "/reminders":
            pending = reminders.pending() if reminders else []
            print("\n".join(f"  #{r.id} {r.when} {r.text}" for r in pending) if pending else "  没有待办的提醒")
            continue
        if text.startswith("/"):
            print(f"未知命令：{text}，/help 查看可用命令。")
            continue

        # 模型每出几个字：立刻打印，并喂给语音流（语音流在后台合成、播放）。持有"说话锁"，主动发言会等这段说完
        print("阿米娅> ", end="", flush=True)
        try:
            async with pipeline.speaking:
                speaker = pipeline.start_speaking() if settings.app.speak_replies else None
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
