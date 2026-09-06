"""关键词检索（BM25）的测试。装没装 jieba 都应该通过。"""

from amiya.memory.keywords import KeywordIndex, tokenize


def test_tokenize_keeps_numbers_and_words_whole_and_drops_function_words():
    tokens = tokenize("张三的电话是 13800001234，邮箱 zhang.san@x.com，版本 v1.2")
    assert "13800001234" in tokens and "v1.2" in tokens and "zhang.san" in tokens
    assert "张三" in tokens                                  # jieba 切出人名；两字切分也恰好是它
    assert "的" not in tokens and "是" not in tokens and "，" not in tokens
    assert tokenize("今天怎么样") == [] or "今天" not in tokenize("今天怎么样")   # 泛指词不算


def test_keyword_index_finds_exact_names_and_scores_in_unit_range():
    texts = ["张三的电话是13800001234", "李四的电话是13900005678", "食堂周三供应咖喱饭", "设备借用要提前一天登记"]
    index = KeywordIndex(texts)

    hits = index.search("张三的电话", top_k=4, min_score=0.0)
    assert hits[0] == (0, 1.0)                                                     # 查询词全部命中：满分
    assert [i for i, _ in hits][:2] == [0, 1] and hits[1][1] < hits[0][1]          # 李四那条只沾了"电话"，排第二、分更低
    assert all(0 < score <= 1.0 for _, score in hits)

    assert index.search("13900005678", top_k=4, min_score=0.3) == [(1, 1.0)]       # 数字精确命中
    assert index.search("咖喱饭", top_k=4, min_score=0.3)[0][0] == 2
    assert index.search("今天天气怎么样", top_k=4, min_score=0.3) == []             # 一个词都不沾：没有结果
    assert index.search("", top_k=4, min_score=0.0) == [] and KeywordIndex([]).search("张三", 4, 0.0) == []


def test_keyword_min_score_drops_weak_partial_matches():
    index = KeywordIndex(["博士周三要交项目报告", "博士周三去看牙医", "博士喜欢喝咖啡"])
    hits = index.search("周三的项目报告交了吗", top_k=3, min_score=0.0)
    assert hits[0][0] == 0 and hits[0][1] > 0.6                                    # 几乎全部命中（库里没有的词也占一点分母）
    assert hits[1][0] == 1 and hits[1][1] < 0.3                                    # 只沾了"周三"：有分但很低
    assert [i for i, _ in index.search("周三的项目报告交了吗", top_k=3, min_score=0.3)] == [0]   # 阈值把它挡掉


def test_single_matched_word_in_a_long_query_is_not_a_full_hit():
    index = KeywordIndex(["阿米娅睁大了眼睛，说食堂的饭凉了", "凯尔希医生在办公室看报告", "罗德岛的会议开到很晚"])
    hits = index.search("食堂周三供应什么菜", top_k=3, min_score=0.0)
    assert hits and hits[0][0] == 0 and hits[0][1] < 0.5                           # 五个词只沾一个"食堂"：远不到满分
    assert index.search("食堂周三供应什么菜", top_k=3, min_score=0.3) == []          # 过不了阈值，不会被塞进上下文
