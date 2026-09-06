"""从模型的回复里取出情绪标签。

提示词让模型在每句回复开头用【】标出情绪，例如 "【开心】博士，早上好。"。回复是流式来的，几个字几个字到，
所以要先攒着开头这几个字：看到 "】" 就把标签取出来、把剩下的放行；攒够 MAX_HEAD 个字还没见到标签，
说明这句没有标签，把攒的全部放行。标签不打印、不念、不发给客户端，只用来切表情（和以后选语音情感）。
"""

MAX_HEAD = 8


class EmotionTagFilter:

    def __init__(self, known: set[str]):
        self.known = known
        self._head = ""            # 攒着还没放行的开头
        self._decided = False      # 这句的开头已经处理过（有没有标签都算），之后的片段直接放行

    def feed(self, piece: str) -> tuple[str | None, str]:
        """喂一个片段，返回 (这次识别出的情绪或 None, 该输出的文字)。"""
        if self._decided:
            return None, piece
        self._head += piece
        if not self._head:
            return None, ""
        if "】" in self._head:
            head, self._head, self._decided = self._head, "", True
            tag, rest = head.split("】", 1)
            tag = tag.strip().lstrip("【").strip()
            if head.lstrip().startswith("【") and tag in self.known:
                return tag, rest.lstrip()
            return None, head                                    # 不是我们认识的标签：原样放行
        if not self._head.lstrip().startswith("【") or len(self._head) > MAX_HEAD:
            head, self._head, self._decided = self._head, "", True
            return None, head
        return None, ""                                          # 还在攒，先不输出

    def flush(self) -> str:
        """流结束了：把还攒着的文字放行。"""
        head, self._head, self._decided = self._head, "", True
        return head
