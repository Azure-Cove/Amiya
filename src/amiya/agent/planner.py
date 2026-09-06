"""任务规划与工具选择（骨架）。

设想的职责：拿到用户输入和可用工具列表后，决定这一轮要不要调用工具、调用哪些。
在 OpenAI 风格的函数调用里，"选工具"这一步其实是模型自己做的：
我们把工具描述通过 tools 参数传给模型，模型在回复里给出 tool_calls。
所以 planner 目前只需要做一件事：准备好这一轮允许模型使用的工具列表。

TODO:
  - 根据用户意图 / 当前状态过滤工具（比如安静时段不给"播放音乐"工具）
  - 多步任务的分解（如果以后需要）
"""

from amiya.tools.registry import ToolRegistry


class Planner:

    def __init__(self, registry: ToolRegistry):
        self.registry = registry

    def select_tools(self, user_text: str) -> list[dict]:
        """返回本轮传给模型的工具描述（OpenAI tools 格式）。目前返回全部已注册工具。"""
        return self.registry.openai_schemas()
