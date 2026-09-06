"""权限与危险操作确认：每次工具调用执行前先过这里，得到"允许"或"不允许"。

判定顺序（先命中先生效）：
  1. 工具在配置的 deny 列表里            -> 不允许（配置禁用）
  2. 工具不是危险工具                    -> 允许
  3. 危险工具但在配置的 auto_allow 里     -> 允许
  4. 危险工具且没有确认渠道（asker）      -> 不允许
  5. 危险工具，问用户                    -> 用户同意才允许

防的是什么，加工具时对照：
  - 模型犯错（删错文件、写错路径）
  - 外来内容对模型的指令注入（网页里藏着"删掉所有东西"）
  - 失控循环（每轮工具调用次数的上限在 agent/runtime.py）
不防坐在电脑前的人本身，也不提供"执行任意代码"的能力。
判定永远在这里做，不听模型自己说"这次是安全的"。

确认的方式由 asker 决定：命令行模式是线程里的 input()，唤醒词模式是问一句再听回答。
远端客户端发起的对话要在那个客户端上确认：conversation.py 在处理前把客户端的确认函数放进 current_asker，
这里优先用它；没有就用构造时给的默认渠道。ContextVar 会跟着这一次异步调用链走，几路对话互不干扰。
"""

import json
import logging
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Awaitable, Callable

from amiya.tools.registry import Tool

logger = logging.getLogger(__name__)

Asker = Callable[[str], Awaitable[bool]]
current_asker: ContextVar[Asker | None] = ContextVar("current_asker", default=None)   # 这一轮由谁来确认


@dataclass
class Decision:
    allowed: bool
    reason: str


class PermissionGuard:

    def __init__(self, asker: Asker | None, auto_allow: list[str], deny: list[str]):
        self.asker = asker
        self.auto_allow = set(auto_allow)
        self.deny = set(deny)

    async def check(self, tool: Tool, arguments: dict) -> Decision:
        """按文件头的顺序判定。返回的 reason 会原样告诉模型，所以要写成人话。"""
        if tool.name in self.deny:
            return Decision(False, f"工具 {tool.name} 已被配置禁用")
        if not tool.dangerous:
            return Decision(True, "普通工具")
        if tool.name in self.auto_allow:
            return Decision(True, "配置允许免确认")
        asker = current_asker.get() or self.asker
        if asker is None:
            return Decision(False, f"{tool.name} 是高风险操作，但当前模式无法向博士确认，已放弃执行")

        # 提问要能念出来（语音模式下她会把这句话说出口），所以不用 JSON，参数用"名字是值"念
        summary = "，".join(f"{key}是{value}" for key, value in arguments.items())[:100]
        question = f"我准备执行高风险操作 {tool.name}，{summary}。可以吗？" if summary else f"我准备执行高风险操作 {tool.name}，可以吗？"
        agreed = await asker(question)
        logger.info("危险操作确认 %s %s -> %s", tool.name, arguments, "同意" if agreed else "拒绝")
        if agreed:
            return Decision(True, "博士已确认")
        return Decision(False, "博士拒绝了这次操作")
