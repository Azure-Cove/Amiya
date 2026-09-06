"""向量的小工具：归一化、批量嵌入、余弦排序。记忆库和资料库都用这里，不各写一份。

余弦相似度的直觉：向量是句子在语义空间里的坐标，两句话意思越近夹角越小。
每个向量事先归一化成长度 1，点积就等于余弦，一步到位。几千条的矩阵点积是微秒级的。
"""

import numpy as np

from amiya.llm.base import LLMClient


def normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 0 else vector


async def embed_texts(llm: LLMClient, texts: list[str], batch_size: int = 16) -> list[np.ndarray]:
    """把若干段文本变成归一化后的 float32 向量，分批调用嵌入接口。顺序与输入一致。"""
    vectors: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        for raw in await llm.embed(texts[start:start + batch_size]):
            vectors.append(normalize(raw))
    return vectors


def top_matches(matrix: np.ndarray, query: np.ndarray, top_k: int, min_similarity: float) -> list[tuple[int, float]]:
    """矩阵每行一个归一化向量；返回与 query 余弦最高的前 top_k 行的 (行号, 相似度)，低于 min_similarity 的不要。"""
    if matrix.size == 0:
        return []
    similarities = matrix @ query
    order = np.argsort(-similarities)[:top_k]
    return [(int(i), float(similarities[i])) for i in order if similarities[i] >= min_similarity]
