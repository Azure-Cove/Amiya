"""Amiya 自身的 HTTP / WebSocket 服务（骨架）。

计划用 FastAPI + uvicorn。它们都是 asyncio 的，可以和主循环跑在同一个事件循环里：
    server = uvicorn.Server(uvicorn.Config(app, host=..., port=...))
    asyncio.create_task(server.serve())
"""
