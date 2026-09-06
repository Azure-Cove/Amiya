"""路由（骨架）。

计划：
  POST /chat          文字对话，返回回复
  POST /speak         把文本合成语音，返回 wav
  GET  /status        Agent 状态
  GET  /memory        查看记忆；DELETE /memory/{id} 删除
  WS   /voice         语音流（以后）
"""
