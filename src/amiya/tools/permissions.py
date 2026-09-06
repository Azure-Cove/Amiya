"""权限与危险操作确认（骨架）。

删除文件、发送消息、关闭服务这类操作，执行前必须让用户点头。
确认方式取决于运行模式：命令行里是 input()，语音模式下是问一句"要执行吗"并听回答。
所以这里只定义接口，具体怎么问由 main.py 注入的 asker 决定。
"""

from typing import Awaitable, Callable


class PermissionGuard:

    def __init__(self, asker: Callable[[str], Awaitable[bool]] | None = None):
        # asker(问题文本) -> 用户是否同意
        self.asker = asker

    async def confirm(self, tool_name: str, arguments: dict) -> bool:
        """询问用户是否允许执行。没有配置 asker 时一律拒绝，宁可不做。"""
        raise NotImplementedError("TODO: 组织提问文本 -> await self.asker(...)")
