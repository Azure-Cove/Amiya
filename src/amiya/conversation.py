"""一次问答的统一入口：命令行、本机语音、远端客户端都从这里进，主动开口也从这里出。

respond(text, source, sink, asker) 做的事，按顺序：
  1. 拿说话锁（同一时刻只有一段话在说，见 audio/pipeline.py）
  2. 终端打印这句话，并广播给所有连着的客户端（手机上也能看到电脑前说了什么）
  3. 开一条语音流。sink 决定合成好的音频去哪：本机发起的在本机播；客户端发起的推给那个客户端
     （已定决策：谁问的就在谁那里响，本机不播）
  4. 流式跑 runtime.handle_input：每个文字片段先过情绪标签过滤（avatar/emotion.py），
     标签用来切表情、发 emotion 事件，不打印不念；其余文字打印、广播、喂给语音流
  5. 这一轮的危险操作由谁确认，用 permissions.current_asker 告诉权限判定：客户端发起就在客户端弹确认，
     本机发起就用默认渠道（终端问一句 / 语音问一句）
announce(text) 是主动开口（proactive/）：打印、广播、本机播放并推给所有客户端，记进短期记忆。
"""

import logging

from amiya.agent.runtime import AgentRuntime
from amiya.api.hub import EventHub
from amiya.audio.pipeline import VoicePipeline
from amiya.audio.speech_stream import Sink, merge_sinks
from amiya.avatar.emotion import EmotionTagFilter
from amiya.llm.base import Message
from amiya.tools.permissions import Asker, current_asker

logger = logging.getLogger(__name__)


class Conversation:

    def __init__(self, runtime: AgentRuntime, pipeline: VoicePipeline, hub: EventHub,
                 speak_locally: bool, restore_prompt: bool, emotion_names: set[str] | None = None, avatar=None):
        self.runtime = runtime
        self.pipeline = pipeline
        self.hub = hub
        self.speak_locally = speak_locally    # 本机发起的对话要不要在本机播放（命令行模式看 speak_replies）
        self.restore_prompt = restore_prompt  # 命令行模式下，她主动开口后把"博士> "提示符补回来
        self.emotion_names = emotion_names or set()   # 认识的情绪标签；空集合 = 不做标签过滤
        self.avatar = avatar                  # avatar/puppeteer.py 的 Puppeteer，没接形象时为 None

    def _set_emotion(self, name: str) -> None:
        self.hub.publish({"type": "emotion", "value": name})
        if self.avatar is not None:
            self.avatar.set_emotion(name)

    async def respond(self, text: str, source: str = "terminal", sink: Sink | None = None,
                      asker: Asker | None = None, name: str = "", speak: bool = True) -> str:
        """处理博士的一句话，返回完整回复（不含情绪标签）。source 是 terminal / voice / api，name 是远端客户端的名字，speak=False 不合成语音。"""
        async with self.pipeline.speaking:
            if source != "terminal":                          # 命令行里这句话是博士自己敲的，已经在屏幕上
                print(f"博士{f'（{name}）' if name else ''}> {text}")
            self.hub.publish({"type": "user", "text": text, "source": source, "name": name})
            print("阿米娅> ", end="", flush=True)

            if sink is None and self.speak_locally:
                sink = self.pipeline.local
            speaker = self.pipeline.start_speaking(sink) if (sink is not None and speak) else None
            tags = EmotionTagFilter(self.emotion_names)
            pieces: list[str] = []

            def emit(piece: str) -> None:
                print(piece, end="", flush=True)
                pieces.append(piece)
                self.hub.publish({"type": "text", "piece": piece})
                if speaker is not None:
                    speaker.feed(piece)

            token = current_asker.set(asker)
            try:
                async for piece in self.runtime.handle_input(text):
                    emotion, piece = tags.feed(piece)
                    if emotion:
                        self._set_emotion(emotion)
                    if piece:
                        emit(piece)
                rest = tags.flush()
                if rest:
                    emit(rest)
                print()
                if speaker is not None:
                    await speaker.finish()
            finally:
                current_asker.reset(token)
            reply = "".join(pieces)
            self.hub.publish({"type": "done", "reply": reply})
            return reply

    async def announce(self, text: str) -> None:
        """主动开口：本机播（语音模式或开了 speak_replies）并推给所有客户端。"""
        tags = EmotionTagFilter(self.emotion_names)
        emotion, text = tags.feed(text)
        text = (text + tags.flush()).strip()
        if emotion:
            self._set_emotion(emotion)
        print(f"\n阿米娅> {text}")
        if self.restore_prompt:
            print("博士> ", end="", flush=True)
        self.hub.publish({"type": "proactive", "text": text})
        sinks = [self.hub.audio_sink] + ([self.pipeline.local] if self.speak_locally else [])
        await self.pipeline.speak(text, merge_sinks(*sinks))
        self.runtime.memory.short_term.add_turn([Message(role="assistant", content=text)])
