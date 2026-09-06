"""文件操作工具（骨架）：读、写、列目录、删除（删除为高风险）。

安全约束：只允许访问配置里白名单目录下的路径，见 utils/security.py 的 TODO。
"""

from amiya.tools.registry import ToolRegistry


def register(registry: ToolRegistry) -> None:
    # TODO: read_file / write_file / list_dir / delete_file(dangerous=True)
    pass
