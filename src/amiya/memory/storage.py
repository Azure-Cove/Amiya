"""长期记忆的存储层：SQLite（骨架）。

设计：一张表存所有记忆，向量直接以 JSON 文本存在同一行里，
检索时全部读出来用 numpy 算相似度。记忆条数在几千以内时完全够用，不需要向量数据库。

表结构（TODO 建表）：
  memories(
    id INTEGER PRIMARY KEY,
    content TEXT,          -- 一句话描述
    kind TEXT,             -- preference / person / plan / event / fact
    importance REAL,
    embedding TEXT,        -- JSON 数组
    created_at TEXT,
    last_used_at TEXT
  )
"""

from pathlib import Path


class MemoryStorage:

    def __init__(self, db_path: Path):
        self.db_path = db_path

    def open(self) -> None:
        """连接数据库并确保表存在。"""
        raise NotImplementedError("TODO: sqlite3.connect + CREATE TABLE IF NOT EXISTS")

    def insert(self, content: str, kind: str, importance: float, embedding: list[float]) -> int:
        """写入一条记忆，返回 id。"""
        raise NotImplementedError

    def all(self) -> list[dict]:
        """读出全部记忆（含向量），供检索用。"""
        raise NotImplementedError

    def delete(self, memory_id: int) -> None:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError
