"""工具调用分发：所有工具调用的唯一出入口。

dispatch() 拿到模型给的一次调用，按顺序做五件事：
  1. 查找工具，找不到就告诉模型
  2. 权限判定（tools/permissions.py），不允许就告诉模型原因
  3. 带超时执行
  4. 结果太长就截断
  5. 写一行日志：工具名、参数、耗时、结果开头
无论哪一步出错，都返回一段文字而不是抛异常，这样模型能看到发生了什么并自行调整，对话不会中断。
沙箱的规则只需要写一次，因为门只有这一扇。
"""

import asyncio
import logging
import time

from amiya.llm.base import ToolCall
from amiya.tools.permissions import PermissionGuard
from amiya.tools.registry import ToolRegistry
from amiya.utils.security import SandboxViolation

logger = logging.getLogger(__name__)


class ToolDispatcher:

    def __init__(self, registry: ToolRegistry, permissions: PermissionGuard,
                 timeout_seconds: float, max_result_chars: int):
        self.registry = registry
        self.permissions = permissions
        self.timeout_seconds = timeout_seconds
        self.max_result_chars = max_result_chars

    async def dispatch(self, call: ToolCall) -> str:
        """执行一次工具调用，返回给模型看的结果文本。"""
        started = time.perf_counter()

        # 1. 查找
        try:
            tool = self.registry.get(call.name)
        except KeyError:
            return f"错误：没有名为 {call.name} 的工具，可用的有：{', '.join(self.registry.names())}"

        # 2. 权限
        decision = await self.permissions.check(tool, call.arguments)
        if not decision.allowed:
            logger.info("工具 %s 未执行：%s", call.name, decision.reason)
            return f"未执行：{decision.reason}"

        # 3. 执行
        try:
            result = await asyncio.wait_for(tool.handler(**call.arguments), timeout=self.timeout_seconds)
        except asyncio.TimeoutError:
            result = f"错误：工具 {call.name} 超过 {self.timeout_seconds:g} 秒仍未完成，已放弃"
        except SandboxViolation as e:
            result = f"拒绝：{e}"
        except TypeError as e:
            # 模型给了不存在的参数名或漏了必填参数，handler(**arguments) 会在这里报错。
            # 流式返回的参数偶尔会被服务端弄坏成空的 {}（实测约十次里一次），明确要它重调一次
            result = f"错误：参数不对（{e}）。请按工具说明补全参数，重新调用一次"
        except Exception as e:
            logger.exception("工具 %s 执行出错", call.name)
            result = f"错误：{type(e).__name__}: {e}"

        # 4. 截断
        if len(result) > self.max_result_chars:
            result = result[:self.max_result_chars] + f"\n…（结果过长，已截断，原始长度 {len(result)} 字）"

        # 5. 日志
        elapsed = time.perf_counter() - started
        logger.info("工具 %s 参数=%s 耗时=%.2fs 结果=%s", call.name, call.arguments, elapsed, result[:80].replace("\n", " "))
        return result
