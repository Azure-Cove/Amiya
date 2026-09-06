"""记忆检索：给一句话，找出最相关的几条长期记忆。

四步：查询向量 -> 与内存里的向量矩阵做一次点积（就是余弦相似度）-> 加权打分 -> 阈值与 top_k。

余弦相似度的直觉：向量是句子在语义空间里的坐标，两句话意思越近夹角越小。
每个向量事先归一化成长度 1，点积就等于余弦，一步到位。
几千条记忆的矩阵点积是微秒级的，这就是为什么不需要向量数据库。

向量矩阵启动时从 storage 读一次放在内存里，之后每次写入或删除后调用 refresh() 整个重建：
几千条重建也只要几毫秒，比维护增量简单得多。
"""

from datetime import datetime

import numpy as np

from amiya.config import LongTermMemorySettings
from amiya.llm.base import LLMClient
from amiya.memory.storage import MemoryRecord, MemoryStorage
from amiya.utils.time import now


class MemoryRetriever:

    def __init__(self, llm: LLMClient, storage: MemoryStorage, settings: LongTermMemorySettings):
        self.llm = llm
        self.storage = storage
        self.settings = settings
        self._records: list[MemoryRecord] = []
        self._matrix = np.zeros((0, 0), dtype=np.float32)
        self.refresh()

    def refresh(self) -> None:
        """从数据库重新读出全部记忆，摞成一个矩阵，每行一条记忆的向量。"""
        self._records = self.storage.all()
        if self._records:
            self._matrix = np.stack([record.embedding for record in self._records])
        else:
            self._matrix = np.zeros((0, 0), dtype=np.float32)

    async def embed(self, text: str) -> np.ndarray:
        """把一句话变成归一化后的 float32 向量。写入和查询都用它，保证同一种算法。"""
        vector = np.asarray((await self.llm.embed([text]))[0], dtype=np.float32)
        norm = np.linalg.norm(vector)
        return vector / norm if norm > 0 else vector

    def rank(self, query_vector: np.ndarray, top_k: int, min_similarity: float) -> list[tuple[MemoryRecord, float]]:
        """对全部记忆打分，返回得分最高的前 top_k 条及其余弦相似度；相似度低于 min_similarity 的直接排除。

        得分 = 相似度 × w1 + 重要性 × w2 + 新近度 × w3。
        新近度 = 1 / (1 + 天数 / 30)：今天记的是 1，一个月前的是 0.5。
        这样"博士对花生过敏"这种高重要性的记忆，在稍微沾边的问题里也能浮上来。
        """
        if not self._records:
            return []
        similarities = self._matrix @ query_vector
        today = now()
        scored = []
        for record, similarity in zip(self._records, similarities):
            if similarity < min_similarity:
                continue
            days = max((today - datetime.fromisoformat(record.created_at)).days, 0)
            recency = 1 / (1 + days / 30)
            score = (self.settings.weight_similarity * float(similarity)
                     + self.settings.weight_importance * record.importance
                     + self.settings.weight_recency * recency)
            scored.append((record, float(similarity), score))
        scored.sort(key=lambda item: item[2], reverse=True)
        return [(record, similarity) for record, similarity, _ in scored[:top_k]]

    async def search(self, query: str, top_k: int | None = None) -> list[MemoryRecord]:
        """完整的一次检索：向量化、打分、取前几条，并把用到的记忆标记为"刚用过"。"""
        if not self._records:
            return []                                    # 库是空的，省掉一次嵌入调用（每次约 0.2 到 0.8 秒）
        query_vector = await self.embed(query)
        matches = self.rank(query_vector, top_k or self.settings.retrieval_top_k, self.settings.retrieval_min_score)
        if not matches:
            return []
        ids = [record.id for record, _ in matches]
        self.storage.touch(ids)
        self.refresh()                                   # 让缓存里的 use_count / last_used_at 跟上数据库
        by_id = {record.id: record for record in self._records}
        return [by_id[memory_id] for memory_id in ids if memory_id in by_id]
