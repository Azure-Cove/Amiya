"""记忆检索：给一句话，找出最相关的几条长期记忆。

两路并行：
  向量路  查询向量 -> 与内存里的向量矩阵做一次点积（就是余弦相似度，见 vectors.py）
  关键词路  BM25（keywords.py），负责人名、数字、编号这类向量容易糊掉的精确信息，得分 0 到 1
然后一起加权打分（相似度、重要性、新近度、关键词四项）、阈值、top_k。
几千条记忆的矩阵点积是微秒级的，这就是为什么不需要向量数据库。

向量矩阵和关键词索引启动时从 storage 读一次放在内存里，之后每次写入或删除后调用 refresh() 整个重建：
几千条重建也只要几十毫秒，比维护增量简单得多。
"""

from datetime import datetime

import numpy as np

from amiya.config import LongTermMemorySettings
from amiya.llm.base import LLMClient
from amiya.memory.keywords import KeywordIndex
from amiya.memory.storage import MemoryRecord, MemoryStorage
from amiya.memory.vectors import embed_texts
from amiya.utils.time import now


class MemoryRetriever:

    def __init__(self, llm: LLMClient, storage: MemoryStorage, settings: LongTermMemorySettings):
        self.llm = llm
        self.storage = storage
        self.settings = settings
        self._records: list[MemoryRecord] = []
        self._matrix = np.zeros((0, 0), dtype=np.float32)
        self._keywords = KeywordIndex([])
        self.refresh()

    def refresh(self) -> None:
        """从数据库重新读出全部记忆，向量摞成一个矩阵（每行一条），并重建关键词索引。"""
        self._records = self.storage.all()
        if self._records:
            self._matrix = np.stack([record.embedding for record in self._records])
        else:
            self._matrix = np.zeros((0, 0), dtype=np.float32)
        self._keywords = KeywordIndex([record.content for record in self._records])

    async def embed(self, text: str) -> np.ndarray:
        """把一句话变成归一化后的 float32 向量。写入和查询都用它，保证同一种算法。"""
        return (await embed_texts(self.llm, [text]))[0]

    def rank(self, query_vector: np.ndarray, top_k: int, min_similarity: float,
             keyword_scores: dict[int, float] | None = None) -> list[tuple[MemoryRecord, float]]:
        """对全部记忆打分，返回得分最高的前 top_k 条及其余弦相似度。

        得分 = 相似度 × w1 + 重要性 × w2 + 新近度 × w3 + 关键词得分 × w4。
        新近度 = 1 / (1 + 天数 / 30)：今天记的是 1，一个月前的是 0.5。
        这样"博士对花生过敏"这种高重要性的记忆，在稍微沾边的问题里也能浮上来。
        相似度低于 min_similarity 的直接排除，除非关键词这一路命中了它（keyword_scores 是 行号 -> 得分）。
        """
        if not self._records:
            return []
        similarities = self._matrix @ query_vector
        keyword_scores = keyword_scores or {}
        today = now()
        scored = []
        for index, (record, similarity) in enumerate(zip(self._records, similarities)):
            keyword = keyword_scores.get(index, 0.0)
            if similarity < min_similarity and keyword == 0.0:
                continue
            days = max((today - datetime.fromisoformat(record.created_at)).days, 0)
            recency = 1 / (1 + days / 30)
            score = (self.settings.weight_similarity * float(similarity)
                     + self.settings.weight_importance * record.importance
                     + self.settings.weight_recency * recency
                     + self.settings.weight_keyword * keyword)
            scored.append((record, float(similarity), score))
        scored.sort(key=lambda item: item[2], reverse=True)
        return [(record, similarity) for record, similarity, _ in scored[:top_k]]

    async def search(self, query: str, top_k: int | None = None) -> list[MemoryRecord]:
        """完整的一次检索：向量化、关键词打分、加权排序，并把用到的记忆标记为"刚用过"。"""
        if not self._records:
            return []                                    # 库是空的，省掉一次嵌入调用（每次约 0.2 到 0.8 秒）
        top_k = top_k or self.settings.retrieval_top_k
        query_vector = await self.embed(query)
        keyword_scores = dict(self._keywords.search(query, top_k, self.settings.keyword_min_score))
        matches = self.rank(query_vector, top_k, self.settings.retrieval_min_score, keyword_scores)
        ids = [record.id for record, _ in matches]
        if not ids:
            return []
        self.storage.touch(ids)
        self.refresh()                                   # 让缓存里的 use_count / last_used_at 跟上数据库
        by_id = {record.id: record for record in self._records}
        return [by_id[memory_id] for memory_id in ids if memory_id in by_id]

    def similar_pairs(self, min_similarity: float, limit: int) -> list[tuple[MemoryRecord, MemoryRecord, float]]:
        """库里两两相似度不低于 min_similarity 的记忆对，最像的在前，最多 limit 对。归纳压缩用。"""
        if len(self._records) < 2:
            return []
        similarities = self._matrix @ self._matrix.T
        pairs = []
        for i in range(len(self._records)):
            for j in range(i + 1, len(self._records)):
                if similarities[i, j] >= min_similarity:
                    pairs.append((self._records[i], self._records[j], float(similarities[i, j])))
        pairs.sort(key=lambda item: -item[2])
        return pairs[:limit]
