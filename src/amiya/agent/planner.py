"""任务规划与工具选择。

在 OpenAI 风格的函数调用里，"选哪个工具"是模型自己做的：我们把工具描述通过 tools 参数传给它，
它在回复里给出 tool_calls。所以 planner 只做一件事：决定这一轮允许模型看到哪些工具。
目前的规则只有一条：配置里 deny 的工具不给模型看。

TODO:
  - 根据用户意图或当前状态过滤（比如安静时段不给"播放音乐"）
  - 工具很多时，只给模型看和这句话相关的那些（用向量检索工具描述）
"""

from amiya.tools.registry import ToolRegistry


class Planner:

    def __init__(self, registry: ToolRegistry, deny: list[str]):
        self.registry = registry
        self.deny = set(deny)

    def select_tools(self, user_text: str) -> list[dict]:
        """返回本轮传给模型的工具描述（OpenAI tools 格式）。"""
        return [
            schema for schema in self.registry.openai_schemas()
            if schema["function"]["name"] not in self.deny
        ]
