"""记忆系统的测试：短期记忆、SQLite 存储、向量检索、去重与自动提取。

向量用 4 维的手工数据代替真实嵌入，模型用假的：整套流程不联网也能验证排序和阈值是否正确。
"""

import asyncio
import hashlib

import numpy as np

from amiya.config import LongTermMemorySettings
from amiya.llm.base import ChatResponse, LLMClient, Message, ToolCall
from amiya.memory.long_term import LongTermMemory
from amiya.memory.manager import MemoryManager
from amiya.memory.retrieval import MemoryRetriever
from amiya.memory.short_term import ShortTermMemory
from amiya.memory.storage import MemoryStorage
from amiya.memory.summarizer import EXPIRE_PROMPT, MERGE_PROMPT, SESSION_PROMPT, MemorySummarizer

# 手工指定几句话的"坐标"；没列出的句子用哈希生成一个稳定的随机向量
VECTORS = {
    "博士喜欢喝咖啡": [1.0, 0.0, 0.0, 0.0],
    "博士爱喝咖啡": [0.97, 0.24, 0.0, 0.0],        # 与上一条余弦 0.97：同一条
    "博士现在改喝茶了": [0.85, 0.53, 0.0, 0.0],     # 与第一条余弦 0.85：同一件事的新说法
    "博士下周三要交报告": [0.0, 1.0, 0.0, 0.0],
    "博士对花生过敏": [0.0, 0.0, 1.0, 0.0],
    "博士对海鲜过敏": [0.0, 0.0, 0.85, 0.53],      # 与花生过敏余弦 0.85：同一话题、不同事实
    "想喝点什么": [0.9, 0.1, 0.0, 0.0],
    "能吃花生酱吗": [0.0, 0.0, 0.95, 0.3],
    "最近有什么要紧事": [0.1, 0.95, 0.0, 0.0],
    "讲个笑话": [0.0, 0.0, 0.0, 1.0],
}


class FakeLLM(LLMClient):
    """两种用途：提取时返回预设的 JSON；合并时把旧句和新句拼起来（模拟"保留全部信息"）。"""

    def __init__(self, extract_output: str = "[]", expire_output: str = "[]", session_output: str = "上次聊了咖啡"):
        self.extract_output = extract_output
        self.expire_output = expire_output
        self.session_output = session_output
        self.expire_input = ""

    async def chat(self, messages, tools=None):
        if messages[0].content == EXPIRE_PROMPT.format(days=30):
            self.expire_input = messages[1].content
            return ChatResponse(message=Message(role="assistant", content=self.expire_output), usage={})
        if messages[0].content == SESSION_PROMPT:
            return ChatResponse(message=Message(role="assistant", content=self.session_output), usage={})
        if messages[0].content == MERGE_PROMPT:
            lines = {line.split("：", 1)[0]: line.split("：", 1)[1] for line in messages[1].content.splitlines()}
            old, new = lines["旧"], lines["新"]
            answer = "不同" if "海鲜" in new else f"{old}，现在{new}"   # 模拟模型：两种过敏原是两件事
            return ChatResponse(message=Message(role="assistant", content=answer), usage={})
        return ChatResponse(message=Message(role="assistant", content=self.extract_output), usage={})

    async def chat_stream(self, messages, tools=None):
        yield ("text", "")

    async def embed(self, texts):
        vectors = []
        for text in texts:
            if text in VECTORS:
                vectors.append(VECTORS[text])
            else:
                seed = int(hashlib.md5(text.encode()).hexdigest(), 16) % (2**32)
                vectors.append(np.random.default_rng(seed).random(4).tolist())
        return vectors

    async def close(self):
        pass


def _build(tmp_path, extract_output="[]", expire_output="[]", **overrides):
    settings = LongTermMemorySettings(**overrides)
    llm = FakeLLM(extract_output, expire_output)
    storage = MemoryStorage(tmp_path / "m.sqlite3")
    retriever = MemoryRetriever(llm, storage, settings)
    return LongTermMemory(settings, storage, retriever, MemorySummarizer(llm, "prompt")), storage


# ---------- 短期记忆 ----------

def _turn(i: int) -> list[Message]:
    return [Message(role="user", content=f"问{i}"), Message(role="assistant", content=f"答{i}")]


def test_short_term_keeps_only_recent_turns():
    memory = ShortTermMemory(max_turns=2)
    for i in range(4):
        memory.add_turn(_turn(i))
    assert [m.content for m in memory.recent()] == ["问2", "答2", "问3", "答3"]


def test_short_term_keeps_tool_trace_and_truncates_results():
    memory = ShortTermMemory(max_turns=5, max_tool_result_chars=10)
    memory.add_turn([
        Message(role="user", content="几点"),
        Message(role="assistant", content="我看看", tool_calls=[ToolCall(id="c1", name="get_time", arguments={})]),
        Message(role="tool", content="x" * 100, tool_call_id="c1"),
        Message(role="assistant", content="12 点"),
    ])
    history = memory.recent()
    assert [m.role for m in history] == ["user", "assistant", "tool", "assistant"]
    assert history[1].tool_calls[0].name == "get_time"
    assert history[2].content.startswith("x" * 10) and "已截断" in history[2].content
    assert history[2].tool_call_id == "c1"


# ---------- 存储 ----------

def test_storage_round_trip(tmp_path):
    storage = MemoryStorage(tmp_path / "m.sqlite3")
    vector = np.array([0.6, 0.8, 0.0, 0.0], dtype=np.float32)
    memory_id = storage.insert("博士喜欢喝咖啡", "preference", 0.8, vector, "auto")

    records = storage.all()
    assert len(records) == 1 and records[0].id == memory_id
    assert np.allclose(records[0].embedding, vector) and records[0].use_count == 0

    storage.touch([memory_id])
    storage.update(memory_id, "博士改喝茶了", 0.9, vector)
    record = storage.all()[0]
    assert record.use_count == 1 and record.content == "博士改喝茶了" and record.importance == 0.9

    assert storage.delete(memory_id) and not storage.delete(memory_id)
    assert storage.all() == []
    storage.close()


# ---------- 检索 ----------

def test_retrieval_ranks_by_similarity_and_applies_threshold(tmp_path):
    long_term, _ = _build(tmp_path)
    run = asyncio.run
    for content, kind in [("博士喜欢喝咖啡", "preference"), ("博士下周三要交报告", "plan"), ("博士对花生过敏", "fact")]:
        run(long_term.add(content, kind, 0.8, "auto"))

    assert [r.content for r in run(long_term.search("想喝点什么"))] == ["博士喜欢喝咖啡"]      # 其余低于阈值 0.5
    assert [r.content for r in run(long_term.search("能吃花生酱吗"))] == ["博士对花生过敏"]
    assert run(long_term.search("能吃花生酱吗"))[0].use_count >= 1                          # 用到会计数


def test_retrieval_importance_can_lift_a_close_second(tmp_path):
    # 两条相似度接近时，重要性高的排前面。直接写库绕过去重，因为这两句在 add() 里会被判成同一条
    long_term, storage = _build(tmp_path, retrieval_min_score=0.0)
    storage.insert("博士喜欢喝咖啡", "preference", 0.2, np.array(VECTORS["博士喜欢喝咖啡"], dtype=np.float32), "auto")
    storage.insert("博士爱喝咖啡", "preference", 1.0, np.array(VECTORS["博士爱喝咖啡"], dtype=np.float32), "auto")
    long_term.retriever.refresh()

    top = asyncio.run(long_term.search("想喝点什么", top_k=2))
    assert [r.content for r in top] == ["博士爱喝咖啡", "博士喜欢喝咖啡"]


# ---------- 去重 ----------

def test_add_deduplicates_and_updates(tmp_path):
    long_term, storage = _build(tmp_path)
    run = asyncio.run
    assert run(long_term.add("博士喜欢喝咖啡", "preference", 0.6, "auto")).startswith("已记住 #1")
    assert "已经记得" in run(long_term.add("博士爱喝咖啡", "preference", 0.9, "tool"))        # 0.97 >= 0.95：同一条
    assert len(storage.all()) == 1 and storage.all()[0].importance == 0.9                    # 重要性取较大值
    assert "已经记得" in run(long_term.add(" 博士喜欢喝咖啡。", "preference", 0.5, "auto"))   # 只差标点空白：字面相同，不问模型
    # 0.85：同一件事的新说法 -> 让模型合并新旧两句，而不是直接替换（替换会丢细节）
    assert "已更新记忆 #1" in run(long_term.add("博士现在改喝茶了", "preference", 0.7, "auto"))
    assert storage.all()[0].content == "博士喜欢喝咖啡，现在博士现在改喝茶了" and len(storage.all()) == 1
    assert run(long_term.add("博士对花生过敏", "fact", 0.9, "auto")).startswith("已记住 #2")   # 不相关：新记忆
    # 0.85 也在候选区间，但模型判断"海鲜过敏"和"花生过敏"是两件事 -> 两条都保留
    assert run(long_term.add("博士对海鲜过敏", "fact", 0.9, "auto")).startswith("已记住 #3")
    assert [r.content for r in storage.all()][1:] == ["博士对花生过敏", "博士对海鲜过敏"]
    assert run(long_term.forget(2)) and not run(long_term.forget(2))


# ---------- 自动提取 ----------

def test_learn_from_turn_filters_and_writes(tmp_path):
    output = '好的，结果如下：```json\n[{"content": "博士对花生过敏", "kind": "fact", "importance": 0.9},' \
             ' {"content": "博士今天有点累", "kind": "event", "importance": 0.2},' \
             ' {"content": "博士下周三要交报告", "kind": "计划", "importance": "0.8"}, "垃圾", {"content": ""}]\n```'
    long_term, storage = _build(tmp_path, extract_output=output)
    run = asyncio.run

    assert run(long_term.learn_from_turn("嗯")) == 0                             # 太短，不提取
    assert run(long_term.learn_from_turn("我对花生过敏，下周三要交报告")) == 2   # 0.2 的被过滤，坏条目被忽略
    records = storage.all()
    assert [r.content for r in records] == ["博士对花生过敏", "博士下周三要交报告"]
    assert records[1].kind == "fact" and records[1].importance == 0.8               # 未知类型回落为 fact，字符串数字被转换


def test_manager_runs_extraction_in_background(tmp_path):
    output = '[{"content": "博士对花生过敏", "kind": "fact", "importance": 0.9}]'
    long_term, storage = _build(tmp_path, extract_output=output)
    manager = MemoryManager(ShortTermMemory(5), long_term)

    async def go():
        await manager.remember_turn([Message(role="user", content="我对花生过敏"), Message(role="assistant", content="记住了")])
        assert storage.all() == []            # 刚返回时后台还没跑完
        await manager.wait_background()
        return await manager.recall("能吃花生酱吗")

    recalled = asyncio.run(go())
    assert len(recalled) == 1 and recalled[0].endswith("）博士对花生过敏")     # 带记录日期，画像与检索命中同一条只出现一次


def test_recall_injects_profile_with_dates_even_when_query_is_unrelated(tmp_path):
    long_term, _ = _build(tmp_path, profile_top_k=2)
    manager = MemoryManager(ShortTermMemory(5), long_term)
    run = asyncio.run
    run(long_term.add("博士对花生过敏", "fact", 0.9, "tool"))            # 稳定事实，重要性最高 -> 画像
    run(long_term.add("博士喜欢喝咖啡", "preference", 0.6, "auto"))       # 稳定事实 -> 画像
    run(long_term.add("博士下周三要交报告", "plan", 1.0, "auto"))          # 计划有时效，不进画像

    recalled = run(manager.recall("讲个笑话"))                           # 与谁都不相关：只有画像
    assert [text.split("）", 1)[1] for text in recalled] == ["博士对花生过敏", "博士喜欢喝咖啡"]
    assert all(text.startswith("（") and "月" in text for text in recalled)

    recalled = run(manager.recall("最近有什么要紧事"))                   # 检索命中的排在画像之后
    assert [text.split("）", 1)[1] for text in recalled] == ["博士对花生过敏", "博士喜欢喝咖啡", "博士下周三要交报告"]


# ---------- 归纳压缩与会话摘要 ----------

def test_compact_deletes_expired_and_merges_similar_pairs(tmp_path):
    long_term, storage = _build(tmp_path, expire_output="好的：[2, 99]")     # 模型说 #2 过期；99 不存在，忽略
    run = asyncio.run
    run(long_term.add("博士对花生过敏", "fact", 0.9, "auto"))                  # #1
    run(long_term.add("博士下周三要交报告", "plan", 0.8, "auto"))              # #2 计划，会被判过期
    # 直接写库绕过写入去重，模拟"后来才变得相似"的两条：余弦 0.85，模型会合并
    storage.insert("博士喜欢喝咖啡", "preference", 0.6, np.array(VECTORS["博士喜欢喝咖啡"], dtype=np.float32), "auto")   # #3
    storage.insert("博士现在改喝茶了", "preference", 0.7, np.array(VECTORS["博士现在改喝茶了"], dtype=np.float32), "auto")  # #4
    long_term.retriever.refresh()

    assert run(long_term.compact()) == "记忆整理完成：删除过期 1 条，合并 1 对"
    assert "#2" in long_term.summarizer.llm.expire_input and "#1" not in long_term.summarizer.llm.expire_input   # 只把计划/事件交给模型
    records = {r.id: r for r in storage.all()}
    assert set(records) == {1, 3}                                                # #2 删了，#4 并进 #3
    assert records[3].content == "博士喜欢喝咖啡，现在博士现在改喝茶了" and records[3].importance == 0.7
    assert run(long_term.compact()) == "记忆整理完成：删除过期 0 条，合并 0 对"   # 再跑一次没有可做的


def test_session_summary_is_saved_capped_and_injected_next_time(tmp_path):
    long_term, storage = _build(tmp_path, session_keep=2, summarize_every_turns=3)
    manager = MemoryManager(ShortTermMemory(5), long_term)
    run = asyncio.run
    assert manager.last_session() is None
    assert run(manager.end_session(0)) == []                                     # 一句都没聊：什么都不做

    manager.short_term.add_turn([Message(role="user", content="推荐点咖啡"), Message(role="assistant", content="试试手冲")])
    notes = run(manager.end_session(1))
    assert notes == ["会话摘要：上次聊了咖啡"]                                    # 轮数不够，不做归纳
    assert manager.last_session().endswith("）上次聊了咖啡") and storage.all()[0].kind == "session"

    for _ in range(3):
        run(long_term.save_session("上次聊了别的"))
    sessions = [r for r in storage.all() if r.kind == "session"]
    assert len(sessions) == 2 and all(r.content == "上次聊了别的" for r in sessions)   # 只保留最近两条
    assert long_term.profile() == []                                             # 会话摘要不进画像

    notes = run(manager.end_session(3))
    assert notes[1].startswith("记忆整理完成")                                   # 轮数够了：摘要之后做归纳
