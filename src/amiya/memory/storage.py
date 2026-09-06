"""长期记忆的存储层：SQLite 里的一张表。

每行一条记忆 = 一句话 + 类型 + 重要性 + 向量 + 来源 + 时间戳 + 使用次数。
向量以 float32 二进制存（4096 维约 16 KB），读回来用 numpy.frombuffer，零解析。
这里只做增删查改，不做任何"聪明"的事：相似度在 retrieval.py，去重在 long_term.py。

sqlite3 是同步接口，但本地单文件的读写都在毫秒级，直接在 async 代码里调用即可。
"""

import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from amiya.utils.time import now


@dataclass
class MemoryRecord:
    id: int
    content: str
    kind: str                 # preference / person / plan / event / fact
    importance: float         # 0 到 1
    embedding: np.ndarray     # float32，已归一化
    source: str               # auto = 对话里自动提取；tool = 阿米娅主动调 remember 存的
    created_at: str           # ISO 格式时间
    last_used_at: str
    use_count: int


class MemoryStorage:

    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                content      TEXT    NOT NULL,
                kind         TEXT    NOT NULL,
                importance   REAL    NOT NULL,
                embedding    BLOB    NOT NULL,
                source       TEXT    NOT NULL,
                created_at   TEXT    NOT NULL,
                last_used_at TEXT    NOT NULL,
                use_count    INTEGER NOT NULL DEFAULT 0
            )
        """)
        self._conn.commit()

    def insert(self, content: str, kind: str, importance: float, embedding: np.ndarray, source: str) -> int:
        """写入一条记忆，返回它的 id。"""
        stamp = now().isoformat()
        cursor = self._conn.execute(
            "INSERT INTO memories (content, kind, importance, embedding, source, created_at, last_used_at, use_count) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, 0)",
            (content, kind, importance, np.asarray(embedding, dtype=np.float32).tobytes(), source, stamp, stamp),
        )
        self._conn.commit()
        return cursor.lastrowid

    def update(self, memory_id: int, content: str, importance: float, embedding: np.ndarray) -> None:
        """用新的说法替换一条已有记忆的内容和向量。"""
        self._conn.execute(
            "UPDATE memories SET content = ?, importance = ?, embedding = ? WHERE id = ?",
            (content, importance, np.asarray(embedding, dtype=np.float32).tobytes(), memory_id),
        )
        self._conn.commit()

    def all(self) -> list[MemoryRecord]:
        """读出全部记忆（含向量），按 id 升序。"""
        rows = self._conn.execute("SELECT * FROM memories ORDER BY id").fetchall()
        return [
            MemoryRecord(
                id=row["id"], content=row["content"], kind=row["kind"], importance=row["importance"],
                embedding=np.frombuffer(row["embedding"], dtype=np.float32), source=row["source"],
                created_at=row["created_at"], last_used_at=row["last_used_at"], use_count=row["use_count"],
            )
            for row in rows
        ]

    def touch(self, memory_ids: list[int]) -> None:
        """这些记忆刚被用到：更新最近使用时间，使用次数加一。归纳时靠这两个字段判断哪些值得保留。"""
        stamp = now().isoformat()
        self._conn.executemany(
            "UPDATE memories SET last_used_at = ?, use_count = use_count + 1 WHERE id = ?",
            [(stamp, memory_id) for memory_id in memory_ids],
        )
        self._conn.commit()

    def delete(self, memory_id: int) -> bool:
        """删除一条记忆，返回是否真的删了（id 不存在时返回 False）。"""
        cursor = self._conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        self._conn.commit()
        return cursor.rowcount > 0

    def close(self) -> None:
        self._conn.close()
