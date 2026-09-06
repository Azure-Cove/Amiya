"""文档资料工具：让阿米娅主动在博士导入的资料里查找。

相关资料本来每轮都会按相似度自动注入；这个工具用于博士明确说"在我的笔记里找找"或者
自动注入没命中、她想换个说法再查一次的情况。
"""

from amiya.memory.documents import DocumentStore
from amiya.tools.registry import Tool, ToolRegistry


class DocumentTools:

    def __init__(self, documents: DocumentStore):
        self.documents = documents

    async def search_documents(self, query: str) -> str:
        chunks = await self.documents.search(query, top_k=5)
        if not chunks:
            return "资料库里没有找到相关内容"
        return "\n\n".join(f"【{c.source} 第 {c.chunk_index + 1} 块】{c.content}" for c in chunks)


def register(registry: ToolRegistry, documents: DocumentStore) -> None:
    tools = DocumentTools(documents)
    registry.register(Tool(
        name="search_documents",
        description="在博士导入的文档资料库里按语义查找相关段落，例如笔记、说明书、报告",
        parameters={"type": "object", "properties": {"query": {"type": "string", "description": "要查的内容"}}, "required": ["query"]},
        handler=tools.search_documents,
    ))
