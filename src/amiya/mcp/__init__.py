"""MCP（Model Context Protocol）接入。

MCP 是一个让"工具提供方"和"模型应用"互相发现的协议：服务器是另一个进程（本机子进程走 stdio，
远程服务走 HTTP），它告诉我们有哪些工具、参数长什么样；模型要调时我们通过 JSON-RPC 请求它执行。
MCP 工具的描述格式（name / description / inputSchema）和我们内部的 Tool 几乎一样，所以适配层很薄。

用官方 SDK（pip install mcp，2.x 版本），它本身就是 asyncio 风格的，直接 await 即可。
  client.py    连接一个服务器：打开传输、握手、列工具、调工具、关闭
  adapters.py  MCP 工具 -> 内部 Tool（加服务器前缀、按提示决定是否需要确认）
  manager.py   启动时按 configs/mcp_servers.json 连接全部启用的服务器，把工具注册进 ToolRegistry
  server.py    （可选，尚未实现）把 Amiya 自己的能力作为 MCP 服务器暴露给别的应用
"""
