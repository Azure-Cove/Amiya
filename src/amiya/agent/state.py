"""Agent 当前状态：一个简单的数据类，谁都可以读，只有 runtime 会改。

命令行的 /status 命令、将来的主动行为引擎（判断用户多久没互动）都读这里。
"""

from dataclasses import dataclass, field
from datetime import datetime

from amiya.utils.time import now


@dataclass
class AgentState:
    started_at: datetime = field(default_factory=now)
    last_user_input_at: datetime | None = None
    turn_count: int = 0                 # 已完成的对话轮数
    is_busy: bool = False               # 是否正在处理一次输入（主动行为引擎据此避免打断）
    current_task: str | None = None     # 正在执行的任务描述（工具调用时填）

    def describe(self) -> str:
        """给 /status 命令看的一段文字。"""
        last = self.last_user_input_at.strftime("%H:%M:%S") if self.last_user_input_at else "无"
        return (
            f"启动时间：{self.started_at:%Y-%m-%d %H:%M:%S}\n"
            f"对话轮数：{self.turn_count}\n"
            f"上次输入：{last}\n"
            f"当前任务：{self.current_task or '空闲'}"
        )
