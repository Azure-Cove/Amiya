"""文档资料库的测试：切块、导入与跳过、收件箱同步、检索。嵌入用关键词计数模拟，不联网。"""

import asyncio

import numpy as np

from amiya.config import DocumentSettings
from amiya.llm.base import ChatResponse, LLMClient, Message
from amiya.memory.documents import DocumentStore, split_into_chunks

KEYWORDS = ["咖啡", "报告", "猫"]


class KeywordLLM(LLMClient):
    """向量 = 三个关键词各出现几次，再加一个很小的常数分量，这样"意思"就是关键词。"""

    async def chat(self, messages, tools=None):
        return ChatResponse(message=Message(role="assistant", content=""), usage={})

    async def chat_stream(self, messages, tools=None):
        yield ("text", "")

    async def embed(self, texts):
        return [[float(text.count(k)) for k in KEYWORDS] + [0.01] for text in texts]

    async def close(self):
        pass


def _store(tmp_path, **overrides):
    settings = DocumentSettings(**overrides)
    return DocumentStore(KeywordLLM(), settings, tmp_path / "docs.sqlite3", tmp_path / "inbox")


def test_split_into_chunks_packs_paragraphs_and_splits_long_ones():
    text = "第一段。\n\n第二段很短。\n\n" + "这是很长的一句。" * 30 + "\n\n第四段。"
    chunks = split_into_chunks(text, chunk_chars=60)
    assert chunks[0].startswith("第一段。\n第二段很短。\n这是很长的一句。")   # 小段落和后面的句子攒在一起，直到快满
    assert all(len(c) <= 60 for c in chunks)                     # 没有块超过上限
    assert chunks[-1].endswith("第四段。")
    assert "".join(chunks).count("这是很长的一句。") == 30        # 超长段落按句切开，一句不丢
    assert split_into_chunks("   \n\n  ", 60) == []
    assert split_into_chunks("x" * 130, 60) == ["x" * 60, "x" * 60, "x" * 10]   # 单句超长：硬切


def test_split_into_chunks_respects_markdown_headings():
    text = "# 后勤手册\n\n## 食堂\n\n周三咖喱饭。\n\n晚餐到八点。\n\n## 设备借用\n\n提前一天登记。\n\n" + "逾期停借两周。" * 20
    chunks = split_into_chunks(text, chunk_chars=60)
    assert chunks[0] == "食堂\n周三咖喱饭。\n晚餐到八点。"            # 一个小节一块，开头带标题；空正文的总标题不成块
    assert chunks[1].startswith("设备借用\n提前一天登记。")             # 另一个小节绝不和食堂混在一起
    assert all(c.startswith("设备借用\n") for c in chunks[1:])         # 超长小节切成多块，每块都带标题
    assert all(len(c) <= 60 for c in chunks)


def test_import_skip_unchanged_and_reimport_on_change(tmp_path):
    store = _store(tmp_path, chunk_chars=50)
    inbox = tmp_path / "inbox"
    note = inbox / "咖啡笔记.md"
    note.write_text("手冲咖啡要用 92 度的水。\n\n咖啡豆要现磨。", encoding="utf-8")
    run = asyncio.run

    assert run(store.import_file(note)) == "已导入 咖啡笔记.md（1 块）"
    assert run(store.import_file(note)) == "咖啡笔记.md 没有变化，跳过"
    note.write_text("手冲咖啡要用 92 度的水。\n\n咖啡豆要现磨。\n\n" + "冷萃咖啡要泡十二小时。" * 5, encoding="utf-8")
    assert run(store.import_file(note)).startswith("已导入 咖啡笔记.md（") and store.sources()[0][1] > 1
    assert "不支持的格式" in run(store.import_file(tmp_path / "x.pdf")) or "文件不存在" in run(store.import_file(tmp_path / "x.pdf"))


def test_sync_folder_adds_and_removes(tmp_path):
    store = _store(tmp_path)
    inbox = tmp_path / "inbox"
    (inbox / "sub").mkdir()
    (inbox / "猫.txt").write_text("我家的猫叫小橘，爱睡觉。", encoding="utf-8")
    (inbox / "sub" / "报告.md").write_text("项目报告要在周三前交。", encoding="utf-8")
    (inbox / "图片.png").write_bytes(b"\x89PNG")                  # 不认的格式被忽略
    run = asyncio.run

    assert run(store.sync_folder()) == "资料库同步完成：2 个文件，新导入 2 个，清除 0 个"
    assert [s for s, _ in store.sources()] == ["sub/报告.md", "猫.txt"]
    (inbox / "猫.txt").unlink()
    assert run(store.sync_folder()) == "资料库同步完成：1 个文件，新导入 0 个，清除 1 个"
    assert [s for s, _ in store.sources()] == ["sub/报告.md"]
    assert store.remove("sub/报告.md") == 1 and store.sources() == []


def test_search_returns_best_chunk_with_source_and_threshold(tmp_path):
    store = _store(tmp_path, retrieval_min_score=0.5)
    inbox = tmp_path / "inbox"
    (inbox / "猫.txt").write_text("我家的猫叫小橘。\n\n猫每天吃两顿。", encoding="utf-8")
    (inbox / "咖啡.txt").write_text("手冲咖啡要用 92 度的水，咖啡豆现磨。", encoding="utf-8")
    run = asyncio.run
    run(store.sync_folder())

    results = run(store.search("咖啡怎么冲"))
    assert [c.source for c in results] == ["咖啡.txt"] and results[0].score > 0.9
    assert run(store.search("报告什么时候交")) == []            # 没有相关块：一条都不注入
    assert run(store.search("猫叫什么"))[0].content.startswith("我家的猫叫小橘")


def test_search_keyword_channel_finds_exact_names_and_numbers(tmp_path):
    # 假嵌入只认三个关键词，这两段对它来说"意思"完全一样；只有关键词这一路能分出张三和李四
    store = _store(tmp_path, retrieval_min_score=0.5, chunk_chars=20)     # 每人一块
    inbox = tmp_path / "inbox"
    (inbox / "通讯录.txt").write_text("张三的电话是13800001234。\n\n李四的电话是13900005678。", encoding="utf-8")
    run = asyncio.run
    run(store.sync_folder())

    assert "李四" in run(store.search("李四的电话"))[0].content
    assert "张三" in run(store.search("张三的电话"))[0].content
    assert "13900005678" in run(store.search("13900005678 是谁的号码"))[0].content
