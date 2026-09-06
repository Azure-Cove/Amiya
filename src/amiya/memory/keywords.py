"""关键词检索（BM25）：给向量检索补短板。记忆库和资料库都用这里。

向量比的是"意思"，人名、数字、编号这类精确信息在向量里很容易糊掉：问"张三的电话"，
向量可能把"李四的电话"排在前面。关键词检索只看字面有没有出现。
两路怎么合：各自的得分都在 0 到 1 之间，检索时把关键词得分乘一个权重加到向量相似度上（见 retrieval.py、documents.py）。

分词：优先用 jieba（pip install jieba）；没装时退化成按相邻两字切（"张三喜欢"→ 张三、三喜、喜欢），
能跑但精度差一些。数字和英文单词整个算一个词。"的""是""什么"这类到处都有的虚词不算词，
否则"今天怎么样"会靠一个"今天"把不相干的东西捞出来。

BM25 得分的直觉：一个词在这篇里出现得多、在整个库里出现得少、这篇不算太长，得分就高。
得分再除以"查询里每个词都在一篇平均长度的文本里出现一次"的分数，归一到 0 到 1（超过就按 1 算）。
库里根本没有的词按库里词的平均稀有度计入分母：它们分不出谁更相关，但说明查询里还有别的意思没被命中，
"食堂周三吃什么"只靠一个"食堂"就不该拿满分（实测会把一段顺口提到食堂的闲聊顶到最前面）。
"""

import logging
import math
import re
from collections import Counter

logger = logging.getLogger(__name__)

try:
    import jieba
    jieba.setLogLevel(logging.WARNING)
except ImportError:                     # 退化方案见文件头
    jieba = None

# 一段数字/英文（允许 13800001234、v1.2、gpt-4 这种）或一段连续的汉字
_PIECE = re.compile(r"[0-9a-zA-Z]+(?:[.\-_][0-9a-zA-Z]+)*|[一-鿿]+")

# 常见虚词与泛指词：单字的用于两字切分（含这些字的词对不算），多字的用于 jieba 分出的词
STOP_CHARS = set("的了是我你他她它们这那吗呢吧啊哪谁有在和与及或也都就还很太请能要想会说看给把被对从到为以等个么")
STOP_WORDS = {"什么", "怎么", "怎样", "怎么样", "哪个", "哪些", "哪里", "多少", "为什么", "没有", "可以", "不要", "一下", "一个",
              "一些", "帮我", "这个", "那个", "这些", "那些", "时候", "现在", "今天", "明天", "昨天", "自己", "已经", "还是",
              "或者", "但是", "因为", "所以", "如果", "然后", "知道", "觉得", "应该", "需要", "告诉", "记得", "博士"}


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for piece in _PIECE.findall(text.lower()):
        if not "一" <= piece[0] <= "鿿":
            tokens.append(piece)                                     # 数字、英文：整个是一个词
        elif jieba is not None:
            tokens.extend(t for t in jieba.cut_for_search(piece)
                          if t.strip() and t not in STOP_WORDS and not (len(t) == 1 and t in STOP_CHARS))
        elif len(piece) == 1:
            if piece not in STOP_CHARS:
                tokens.append(piece)
        else:
            tokens.extend(piece[i:i + 2] for i in range(len(piece) - 1)                       # 两字切分
                          if piece[i] not in STOP_CHARS and piece[i + 1] not in STOP_CHARS and piece[i:i + 2] not in STOP_WORDS)
    return tokens


class KeywordIndex:

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(text)) for text in texts]          # 每篇：词 -> 出现次数
        self.lengths = [sum(counts.values()) for counts in self.docs]
        self.avg_length = (sum(self.lengths) / len(self.lengths)) if self.lengths else 1.0
        frequency: Counter = Counter()
        for counts in self.docs:
            frequency.update(counts.keys())                              # 每个词出现在几篇里
        n = len(self.docs)
        self.idf = {term: math.log(1 + (n - f + 0.5) / (f + 0.5)) for term, f in frequency.items()}
        self.idf_unseen = (sum(self.idf.values()) / len(self.idf)) if self.idf else 0.0   # 库里没有的词按平均稀有度算

    def search(self, query: str, top_k: int, min_score: float) -> list[tuple[int, float]]:
        """返回 (篇号, 0 到 1 的得分) 按得分从高到低，低于 min_score 的不要。"""
        query_terms = set(tokenize(query))
        terms = {term for term in query_terms if term in self.idf}
        if not terms:
            return []
        # 满分：查询里每个词在平均长度的一篇里各出现一次，正好是 Σ idf（库里没有的词按平均值计入）
        full_score = sum(self.idf[term] for term in terms) + self.idf_unseen * len(query_terms - terms)
        scored = []
        for index, counts in enumerate(self.docs):
            length_factor = 1 - self.b + self.b * self.lengths[index] / self.avg_length
            score = 0.0
            for term in terms:
                tf = counts.get(term, 0)
                if tf:
                    score += self.idf[term] * tf * (self.k1 + 1) / (tf + self.k1 * length_factor)
            if score > 0:
                scored.append((index, min(score / full_score, 1.0)))
        scored.sort(key=lambda item: -item[1])
        return [(index, score) for index, score in scored[:top_k] if score >= min_score]
