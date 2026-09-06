"""硅基流动（SiliconFlow）客户端。

接口与 OpenAI 兼容：
  POST {base_url}/chat/completions   对话（stream=false 一次返回；stream=true 以 SSE 逐段返回）
  POST {base_url}/embeddings         文本嵌入
直接用 httpx 发 JSON 请求，不引入 openai SDK，这样请求和响应长什么样都能在这里看到。
"""

import json
import logging
from collections.abc import AsyncIterator

import httpx

from amiya.config import EmbeddingSettings, LLMSettings
from amiya.llm.base import ChatResponse, LLMClient, Message, ToolCall

logger = logging.getLogger(__name__)


class SiliconFlowClient(LLMClient):

    def __init__(self, llm: LLMSettings, embedding: EmbeddingSettings, api_key: str):
        self.llm = llm
        self.embedding = embedding
        # 一个长连接复用的客户端；base_url 分别在请求时拼
        self._http = httpx.AsyncClient(
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=max(llm.timeout_seconds, embedding.timeout_seconds),
        )

    def _build_payload(self, messages: list[Message], tools: list[dict] | None, stream: bool) -> dict:
        """把内部的 Message 列表转成 OpenAI 格式的请求体。chat 和 chat_stream 共用。"""
        payload_messages = []
        for m in messages:
            item: dict = {"role": m.role, "content": m.content}
            if m.role == "assistant" and m.tool_calls:
                item["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": json.dumps(tc.arguments, ensure_ascii=False)},
                    }
                    for tc in m.tool_calls
                ]
            if m.role == "tool":
                item["tool_call_id"] = m.tool_call_id
            payload_messages.append(item)

        payload: dict = {
            "model": self.llm.model,
            "messages": payload_messages,
            "temperature": self.llm.temperature,
            "max_tokens": self.llm.max_tokens,
            "stream": stream,
        }
        if tools:
            payload["tools"] = tools
        if self.llm.enable_thinking is not None:
            payload["enable_thinking"] = self.llm.enable_thinking
        return payload

    async def chat(self, messages: list[Message], tools: list[dict] | None = None) -> ChatResponse:
        payload = self._build_payload(messages, tools, stream=False)
        logger.debug("chat 请求：%d 条消息，%d 个工具", len(messages), len(tools or []))
        response = await self._http.post(
            f"{self.llm.base_url}/chat/completions",
            json=payload,
            timeout=self.llm.timeout_seconds,
        )
        if response.status_code != 200:
            raise RuntimeError(f"模型接口返回 {response.status_code}：{response.text[:300]}")
        data = response.json()

        # 把响应解析回 Message
        choice = data["choices"][0]
        raw = choice["message"]
        tool_calls = []
        for tc in raw.get("tool_calls") or []:
            arguments_text = tc["function"].get("arguments") or "{}"
            tool_calls.append(ToolCall(
                id=tc["id"],
                name=tc["function"]["name"],
                arguments=json.loads(arguments_text),
            ))
        reply = Message(role="assistant", content=raw.get("content") or "", tool_calls=tool_calls)
        return ChatResponse(
            message=reply,
            usage=data.get("usage", {}),
            finish_reason=choice.get("finish_reason", ""),
        )

    async def chat_stream(
        self, messages: list[Message], tools: list[dict] | None = None,
    ) -> AsyncIterator[tuple[str, str | list[ToolCall]]]:
        """流式对话。服务端用 SSE 格式一行一行推送：
             data: {"choices":[{"delta":{"content":"博士"}}], ...}
             data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"get_time","arguments":""}}]}}]}
             data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{}"}}]}}]}
             data: {"choices":[], "usage":{...}}        <- 最后一块没有 choices，只有用量
             data: [DONE]
        文字片段来一个产出一个；工具调用的参数是 JSON 碎片，按 index 攒起来，流结束后一次产出。"""
        payload = self._build_payload(messages, tools, stream=True)
        logger.debug("chat_stream 请求：%d 条消息，%d 个工具", len(messages), len(tools or []))
        tool_calls_acc: dict[int, dict] = {}     # index -> {"id", "name", "arguments"}
        async with self._http.stream(
            "POST",
            f"{self.llm.base_url}/chat/completions",
            json=payload,
            timeout=self.llm.timeout_seconds,
        ) as response:
            if response.status_code != 200:
                body = (await response.aread()).decode("utf-8", errors="replace")
                raise RuntimeError(f"模型接口返回 {response.status_code}：{body[:300]}")
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[len("data:"):].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                choices = chunk.get("choices") or []
                if not choices:
                    logger.info("模型用量 %s", chunk.get("usage"))
                    continue
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or ""
                if piece:
                    yield ("text", piece)
                for tc in delta.get("tool_calls") or []:
                    acc = tool_calls_acc.setdefault(tc.get("index", 0), {"id": "", "name": "", "arguments": ""})
                    function = tc.get("function") or {}
                    acc["id"] = tc.get("id") or acc["id"]
                    acc["name"] += function.get("name") or ""
                    acc["arguments"] += function.get("arguments") or ""

        if tool_calls_acc:
            calls = []
            for _, acc in sorted(tool_calls_acc.items()):
                try:
                    arguments = json.loads(acc["arguments"] or "{}")
                except json.JSONDecodeError:
                    logger.warning("工具 %s 的参数不是合法 JSON：%s", acc["name"], acc["arguments"])
                    arguments = {}
                calls.append(ToolCall(id=acc["id"], name=acc["name"], arguments=arguments))
            yield ("tool_calls", calls)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        response = await self._http.post(
            f"{self.embedding.base_url}/embeddings",
            json={"model": self.embedding.model, "input": texts, "encoding_format": "float"},
            timeout=self.embedding.timeout_seconds,
        )
        if response.status_code != 200:
            raise RuntimeError(f"嵌入接口返回 {response.status_code}：{response.text[:300]}")
        data = response.json()
        # 返回顺序按 index 排一下，保证与输入一一对应
        items = sorted(data["data"], key=lambda d: d["index"])
        return [item["embedding"] for item in items]

    async def close(self) -> None:
        await self._http.aclose()
