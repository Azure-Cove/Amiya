"""文档资料库（RAG）：把博士导入的文本文件切块、向量化、存进 SQLite，检索时作为"相关资料"注入上下文。

和长期记忆的区别：记忆是"关于博士的一句话事实"，由模型提取；资料是博士给的原文，不经过模型筛选，
原样切块入库。两者分开存（不同的数据库文件）、分开注入（不同的标题），模型才不会把文档内容误当成关于博士的事实。

导入流程 import_file()：读文本 -> 算哈希（内容没变就跳过）-> 按段落切成不超过 chunk_chars 的块
  -> 分批算向量（向量化时在块前面带上文件名，检索更准）-> 删掉这个文件的旧块、写入新块
sync_folder()：扫一遍收件箱目录，新文件和改过的导入，已删除的把块清掉。启动时会调一次。
检索 search()：和记忆一样两路并行：向量路取相似度最高的几块，关键词路（BM25，keywords.py）负责人名、数字、编号的精确命中，
关键词得分乘权重加到相似度上排序。
"""

import hashlib
import logging
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from amiya.config import DocumentSettings
from amiya.llm.base import LLMClient
from amiya.memory.keywords import KeywordIndex
from amiya.memory.vectors import embed_texts, top_matches
from amiya.utils.time import now

logger = logging.getLogger(__name__)


@dataclass
class DocumentChunk:
    id: int
    source: str          # 文件的标识：收件箱内用相对路径，收件箱外用绝对路径
    chunk_index: int     # 这是文件里的第几块
    content: str
    score: float = 0.0   # 检索时填入的相似度


def split_into_chunks(text: str, chunk_chars: int) -> list[str]:
    """把文本切成不超过 chunk_chars 字、且尽量只讲一个话题的块。

    两步：
      1. Markdown 标题（# 开头的行）是硬边界：一个小节的内容绝不和另一个小节混在一块里，
         每块开头带上所在小节的标题，检索时问"食堂周三吃什么"才能对上"食堂"那一块。
      2. 小节内按段落攒块，快满就开新块；超长段落先按句子切开，单句仍超长就硬切。
    为什么块要小、要单话题：实测一份三个话题混在一起的 200 字文档作为一整块时，
    相关问题的相似度只有 0.40 到 0.49，和无关问题（0.42）分不开；按小节拆开后升到 0.59 到 0.64。
    不做块与块的重叠：简单优先，段落和标题本身就是自然的语义边界。
    """
    # 1. 按标题切成小节：(标题, 正文)
    sections: list[tuple[str, str]] = []
    heading, body_lines = "", []
    for line in text.splitlines():
        if re.match(r"^\s*#{1,6}\s+\S", line):
            sections.append((heading, "\n".join(body_lines)))
            heading, body_lines = line.strip().lstrip("#").strip(), []
        else:
            body_lines.append(line)
    sections.append((heading, "\n".join(body_lines)))

    chunks: list[str] = []
    for heading, body in sections:
        prefix = f"{heading}\n" if heading else ""
        limit = max(chunk_chars - len(prefix), 20)

        # 2a. 正文拆成"单元"：段落，或超长段落切出来的句子
        units: list[str] = []
        for paragraph in re.split(r"\n\s*\n", body):
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            if len(paragraph) <= limit:
                units.append(paragraph)
                continue
            for sentence in re.split(r"(?<=[。！？!?；;\n])", paragraph):
                sentence = sentence.strip()
                while len(sentence) > limit:            # 单句超长：硬切
                    units.append(sentence[:limit])
                    sentence = sentence[limit:]
                if sentence:
                    units.append(sentence)

        # 2b. 把单元攒成块，快满就开新块
        current = ""
        for unit in units:
            if current and len(current) + 1 + len(unit) > limit:
                chunks.append(prefix + current)
                current = unit
            else:
                current = f"{current}\n{unit}" if current else unit
        if current:
            chunks.append(prefix + current)
    return chunks


class DocumentStore:

    def __init__(self, llm: LLMClient, settings: DocumentSettings, db_path: Path, folder: Path):
        self.llm = llm
        self.settings = settings
        self.folder = folder
        self.folder.mkdir(parents=True, exist_ok=True)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                source      TEXT    NOT NULL,
                file_hash   TEXT    NOT NULL,
                chunk_index INTEGER NOT NULL,
                content     TEXT    NOT NULL,
                embedding   BLOB    NOT NULL,
                created_at  TEXT    NOT NULL
            )
        """)
        self._conn.commit()
        self._chunks: list[DocumentChunk] = []
        self._matrix = np.zeros((0, 0), dtype=np.float32)
        self._keywords = KeywordIndex([])
        self._refresh()

    def _refresh(self) -> None:
        """从数据库重新读出全部块，向量摞成矩阵放在内存里，关键词索引也重建（连同文件名一起索引）。"""
        rows = self._conn.execute("SELECT id, source, chunk_index, content, embedding FROM chunks ORDER BY id").fetchall()
        self._chunks = [DocumentChunk(row["id"], row["source"], row["chunk_index"], row["content"]) for row in rows]
        if rows:
            self._matrix = np.stack([np.frombuffer(row["embedding"], dtype=np.float32) for row in rows])
        else:
            self._matrix = np.zeros((0, 0), dtype=np.float32)
        self._keywords = KeywordIndex([f"{Path(chunk.source).stem} {chunk.content}" for chunk in self._chunks])

    def _source_of(self, path: Path) -> str:
        """收件箱里的文件用相对路径做标识，别处的文件用绝对路径。"""
        path = path.resolve()
        if path.is_relative_to(self.folder.resolve()):
            return path.relative_to(self.folder.resolve()).as_posix()
        return str(path)

    def sources(self) -> list[tuple[str, int]]:
        """已导入的文件及各自的块数。"""
        rows = self._conn.execute("SELECT source, COUNT(*) AS n FROM chunks GROUP BY source ORDER BY source").fetchall()
        return [(row["source"], row["n"]) for row in rows]

    def remove(self, source: str) -> int:
        """删掉一个文件的全部块，返回删了几块。"""
        deleted = self._conn.execute("DELETE FROM chunks WHERE source = ?", (source,)).rowcount
        self._conn.commit()
        self._refresh()
        return deleted

    async def import_file(self, path: Path) -> str:
        """导入一个文本文件，返回一句人话说明结果。内容没变就跳过。"""
        path = Path(path)
        if not path.is_file():
            return f"文件不存在：{path}"
        if path.suffix.lower() not in self.settings.extensions:
            return f"不支持的格式 {path.suffix}，目前只认 {', '.join(self.settings.extensions)}"
        text = path.read_text(encoding="utf-8", errors="replace")
        file_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        source = self._source_of(path)

        row = self._conn.execute("SELECT file_hash FROM chunks WHERE source = ? LIMIT 1", (source,)).fetchone()
        if row is not None and row["file_hash"] == file_hash:
            return f"{source} 没有变化，跳过"

        chunks = split_into_chunks(text, self.settings.chunk_chars)
        if not chunks:
            return f"{source} 是空文件，跳过"

        # 向量化时带上文件名：问"报告怎么写"时，《报告格式要求》里的块更容易被找到
        title = path.stem
        vectors = await embed_texts(self.llm, [f"《{title}》{chunk}" for chunk in chunks], self.settings.embed_batch_size)

        stamp = now().isoformat()
        self._conn.execute("DELETE FROM chunks WHERE source = ?", (source,))
        self._conn.executemany(
            "INSERT INTO chunks (source, file_hash, chunk_index, content, embedding, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            [(source, file_hash, i, chunk, vector.tobytes(), stamp) for i, (chunk, vector) in enumerate(zip(chunks, vectors))],
        )
        self._conn.commit()
        self._refresh()
        logger.info("导入文档 %s：%d 块", source, len(chunks))
        return f"已导入 {source}（{len(chunks)} 块）"

    async def sync_folder(self) -> str:
        """让资料库和收件箱目录保持一致。"""
        present = {}
        for path in sorted(self.folder.rglob("*")):
            if path.is_file() and path.suffix.lower() in self.settings.extensions:
                present[self._source_of(path)] = path
        imported = 0
        for source, path in present.items():
            result = await self.import_file(path)
            if result.startswith("已导入"):
                imported += 1
        removed = 0
        for source, _ in self.sources():
            if source not in present and not Path(source).is_absolute():   # 收件箱外手动导入的不动
                self.remove(source)
                removed += 1
        return f"资料库同步完成：{len(present)} 个文件，新导入 {imported} 个，清除 {removed} 个"

    async def search(self, query: str, top_k: int | None = None) -> list[DocumentChunk]:
        """返回与 query 最相关的几块，score 是余弦相似度。

        候选 = 相似度过线的块 ∪ 关键词命中的块；排序分 = 相似度 + keyword_weight × 关键词得分（两者都在 0 到 1）。
        """
        if not self._chunks:
            return []
        top_k = top_k or self.settings.retrieval_top_k
        query_vector = (await embed_texts(self.llm, [query]))[0]
        similarities = self._matrix @ query_vector
        keyword_scores = dict(self._keywords.search(query, top_k, self.settings.keyword_min_score))
        candidates = {index for index, _ in top_matches(self._matrix, query_vector, top_k, self.settings.retrieval_min_score)}
        candidates |= set(keyword_scores)
        ranked = sorted(candidates, key=lambda index: -(similarities[index] + self.settings.keyword_weight * keyword_scores.get(index, 0.0)))
        results = []
        for index in ranked[:top_k]:
            chunk = self._chunks[index]
            results.append(DocumentChunk(chunk.id, chunk.source, chunk.chunk_index, chunk.content, float(similarities[index])))
        return results

    def close(self) -> None:
        self._conn.close()
