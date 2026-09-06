"""可选：把 Amiya 自己的能力（记忆、语音、对话）作为 MCP 服务器暴露给其他应用（尚未实现）。

思路和 client 方向相反：用官方 SDK 2.x 的 MCPServer（from mcp.server.mcpserver import MCPServer）定义
  - tool：amiya_chat(text) / amiya_speak(text) / amiya_recall(query)
  - resource：amiya://memory/recent
然后 server.run("streamable-http") 挂在一个端口上。tests/mcp_echo_server.py 是一个最小示例。
"""
