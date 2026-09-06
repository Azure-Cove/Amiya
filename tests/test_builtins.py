"""内置工具的测试：文件工具在临时目录里跑一遍读写删，系统工具只验证有输出。"""

import asyncio

import pytest

from amiya.tools.builtins.files import FileTools
from amiya.tools.builtins.system import get_current_time, get_system_status
from amiya.tools.registry import ToolRegistry
from amiya.tools.builtins import files as files_module
from amiya.utils.security import SandboxViolation


def test_file_tools_round_trip(tmp_path):
    ws, trash = tmp_path / "workspace", tmp_path / "trash"
    tools = FileTools(ws, trash)
    run = asyncio.run

    assert "已创建" in run(tools.write_file("notes/a.txt", "你好"))
    assert run(tools.read_file("notes/a.txt")) == "你好"
    assert "[目录] notes/" in run(tools.list_dir())
    assert "[文件] notes\\a.txt" in run(tools.list_dir("notes")) or "[文件] notes/a.txt" in run(tools.list_dir("notes"))
    assert run(tools.search_files("*.txt")).endswith("a.txt")

    # 创建不覆盖；覆盖会备份
    assert "已存在" in run(tools.write_file("notes/a.txt", "新内容"))
    assert run(tools.read_file("notes/a.txt")) == "你好"
    assert "旧版本已移到回收站" in run(tools.overwrite_file("notes/a.txt", "新内容"))
    assert run(tools.read_file("notes/a.txt")) == "新内容"
    assert len(list(trash.iterdir())) == 1

    # 删除 = 移到回收站，可恢复
    assert "回收站" in run(tools.delete_file("notes/a.txt"))
    assert not (ws / "notes" / "a.txt").exists()
    assert len(list(trash.iterdir())) == 2
    assert "不存在" in run(tools.delete_file("notes/a.txt"))
    assert "不能删除工作目录本身" in run(tools.delete_file("."))


def test_file_tools_cannot_escape_workspace(tmp_path):
    ws, trash = tmp_path / "workspace", tmp_path / "trash"
    (tmp_path / ".env").write_text("SECRET=1", encoding="utf-8")   # 工作目录之外的敏感文件
    tools = FileTools(ws, trash)
    for coro in [tools.read_file("../.env"), tools.write_file("../evil.txt", "x"),
                 tools.delete_file("../.env"), tools.list_dir("..")]:
        with pytest.raises(SandboxViolation):
            asyncio.run(coro)
    assert (tmp_path / ".env").read_text(encoding="utf-8") == "SECRET=1"


def test_register_file_tools_marks_dangerous_ones(tmp_path):
    registry = ToolRegistry()
    files_module.register(registry, tmp_path / "ws", tmp_path / "trash")
    assert registry.get("delete_file").dangerous and registry.get("overwrite_file").dangerous
    assert not registry.get("read_file").dangerous and not registry.get("write_file").dangerous


def test_system_tools_return_text():
    assert "年" in asyncio.run(get_current_time())
    status = asyncio.run(get_system_status())
    assert "CPU" in status and "内存" in status and "磁盘" in status
