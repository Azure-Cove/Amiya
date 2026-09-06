"""内部事件总线：订阅 / 发布。

publish 会按订阅顺序逐个 await 每个处理函数，处理函数之间不并发，逻辑保持线性。
处理函数抛异常只记日志，不影响其他订阅者。
"""

import logging
from typing import Awaitable, Callable

from amiya.events.models import Event

logger = logging.getLogger(__name__)

Handler = Callable[[Event], Awaitable[None]]


class EventBus:

    def __init__(self):
        self._handlers: dict[str, list[Handler]] = {}

    def subscribe(self, event_type: str, handler: Handler) -> None:
        self._handlers.setdefault(event_type, []).append(handler)

    async def publish(self, event: Event) -> None:
        for handler in self._handlers.get(event.type, []):
            try:
                await handler(event)
            except Exception:
                logger.exception("事件 %s 的处理函数 %s 出错", event.type, handler)
