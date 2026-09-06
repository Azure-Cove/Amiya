"""文件操作工具：只能在工作目录里活动，删除和覆盖都先进回收站。

所有路径参数先经过 resolve_inside()，逃出工作目录会抛 SandboxViolation，分发器把它变成一句拒绝。
"高风险的动作是单独的工具"：write_file 只创建新文件，覆盖要用 overwrite_file，删除用 delete_file，
后两个标记为 dangerous，执行前要博士确认。回收站在工作目录之外，模型自己碰不到。
"""

import shutil
from datetime import datetime
from pathlib import Path

from amiya.tools.registry import Tool, ToolRegistry
from amiya.utils.security import resolve_inside


class FileTools:

    def __init__(self, workspace: Path, trash: Path):
        self.workspace = workspace
        self.trash = trash
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.trash.mkdir(parents=True, exist_ok=True)

    def _move_to_trash(self, target: Path) -> Path:
        """把文件或目录移到回收站，文件名前加时间戳避免重名。delete 和 overwrite 都用它。

        时间戳精确到微秒，万一还重名就追加序号：回收站里的东西绝不能互相覆盖。
        """
        stamp = f"{datetime.now():%Y%m%d_%H%M%S_%f}"
        dest = self.trash / f"{stamp}_{target.name}"
        counter = 1
        while dest.exists():
            dest = self.trash / f"{stamp}_{counter}_{target.name}"
            counter += 1
        shutil.move(str(target), str(dest))
        return dest

    async def list_dir(self, path: str = ".") -> str:
        target = resolve_inside(path, self.workspace)
        if not target.is_dir():
            return f"{path} 不是目录"
        lines = []
        for entry in sorted(target.iterdir()):
            rel = entry.relative_to(self.workspace)
            if entry.is_dir():
                lines.append(f"[目录] {rel}/")
            else:
                lines.append(f"[文件] {rel}  {entry.stat().st_size} 字节")
        return "\n".join(lines) if lines else "（空目录）"

    async def read_file(self, path: str) -> str:
        target = resolve_inside(path, self.workspace)
        if not target.is_file():
            return f"文件不存在：{path}"
        return target.read_text(encoding="utf-8", errors="replace")   # 过长由分发器截断

    async def search_files(self, pattern: str) -> str:
        matches = [p.relative_to(self.workspace) for p in self.workspace.rglob(pattern) if p.is_file()]
        if not matches:
            return f"没有匹配 {pattern} 的文件"
        return "\n".join(str(m) for m in matches[:200])

    async def write_file(self, path: str, content: str) -> str:
        target = resolve_inside(path, self.workspace)
        if target.exists():
            return f"文件已存在：{path}。如果确实要覆盖，请改用 overwrite_file"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"已创建 {path}（{len(content)} 字）"

    async def overwrite_file(self, path: str, content: str) -> str:
        target = resolve_inside(path, self.workspace)
        note = ""
        if target.exists():
            backup = self._move_to_trash(target)
            note = f"，旧版本已移到回收站 {backup.name}"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"已覆盖 {path}（{len(content)} 字）{note}"

    async def delete_file(self, path: str) -> str:
        target = resolve_inside(path, self.workspace)
        if target == self.workspace:
            return "不能删除工作目录本身"
        if not target.exists():
            return f"不存在：{path}"
        dest = self._move_to_trash(target)
        return f"已删除 {path}（移到回收站 {dest.name}，可以恢复）"


def register(registry: ToolRegistry, workspace: Path, trash: Path) -> None:
    tools = FileTools(workspace, trash)
    path_only = {
        "type": "object",
        "properties": {"path": {"type": "string", "description": "相对工作目录的路径"}},
        "required": ["path"],
    }
    path_and_content = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "相对工作目录的路径"},
            "content": {"type": "string", "description": "要写入的全部文本内容"},
        },
        "required": ["path", "content"],
    }
    registry.register(Tool(
        name="list_dir", description="列出工作目录下某个目录里的文件和子目录，path 省略时列出工作目录根",
        parameters={"type": "object", "properties": {"path": {"type": "string", "description": "相对工作目录的路径，默认为根"}}},
        handler=tools.list_dir,
    ))
    registry.register(Tool(name="read_file", description="读取工作目录里一个文本文件的内容",
                           parameters=path_only, handler=tools.read_file))
    registry.register(Tool(
        name="search_files", description="在工作目录里按文件名模式查找文件，例如 *.txt 或 notes/**/*.md",
        parameters={"type": "object", "properties": {"pattern": {"type": "string", "description": "glob 模式"}}, "required": ["pattern"]},
        handler=tools.search_files,
    ))
    registry.register(Tool(name="write_file", description="在工作目录里创建一个新的文本文件；文件已存在时不会覆盖",
                           parameters=path_and_content, handler=tools.write_file))
    registry.register(Tool(name="overwrite_file", description="覆盖工作目录里已有的文本文件，旧版本会进回收站",
                           parameters=path_and_content, handler=tools.overwrite_file, dangerous=True))
    registry.register(Tool(name="delete_file", description="删除工作目录里的文件或目录，实际上是移到回收站",
                           parameters=path_only, handler=tools.delete_file, dangerous=True))
