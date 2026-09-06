"""读写一个小的 JSON 状态文件。

几个对象共用一个文件时，各自只用 update_json 改自己的键：每次都先把文件读回来再合并写回，
不会用自己内存里的旧副本把别人刚写的内容覆盖掉。
"""

import json
from pathlib import Path


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def update_json(path: Path, **changes) -> dict:
    """把 changes 合并进文件，返回合并后的全部内容。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = load_json(path)
    data.update(changes)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data
