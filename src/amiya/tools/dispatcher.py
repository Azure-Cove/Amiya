"""工具调用分发（骨架）：拿到模型给的 ToolCall，找到工具、检查权限、执行、记录。

设想的 dispatch 流程（线性）：
  1. registry.get(call.name)，找不到就返回一段错误文本给模型
  2. 如果 tool.dangerous，调用 permissions.confirm()，用户拒绝就返回"已取消"
  3. result = await tool.handler(**call.arguments)
  4. 把 调用参数 / 结果 / 异常 写进日志
  5. 返回结果文本
"""

import logging

from amiya.llm.base import ToolCall
from amiya.tools.permissions import PermissionGuard
from amiya.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


class ToolDispatcher:

    def __init__(self, registry: ToolRegistry, permissions: PermissionGuard):
        self.registry = registry
        self.permissions = permissions

    async def dispatch(self, call: ToolCall) -> str:
        """执行一次工具调用，返回给模型看的结果文本（出错也返回文本，不抛异常）。"""
        raise NotImplementedError("TODO: 查找 -> 权限 -> 执行 -> 记录")
