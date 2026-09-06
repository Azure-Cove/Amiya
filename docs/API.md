# Amiya API

Amiya 自身的 HTTP / WebSocket 服务。手机、别的电脑、以后的网页端和虚拟形象客户端都通过它和她对话。
代码在 `src/amiya/api/`（`routes.py` 是 HTTP 接口，`server.py` 是 WebSocket 与启动，`hub.py` 是客户端与广播）。

启动 Amiya 后终端会打印服务地址，例如 `http://0.0.0.0:8800`。同一局域网里的设备用电脑的 IP 访问（`ipconfig` 看）。
`/docs` 是自动生成的 Swagger 页面，可以在浏览器里直接试每个 HTTP 接口。

## 开启与鉴权

1. `configs/app.yaml` 的 `api` 段：`enabled`、`host`（`0.0.0.0` 局域网可连，`127.0.0.1` 只本机）、`port`、`confirm_timeout_seconds`。
2. `.env` 里设 `AMIYA_API_TOKEN=一串随机字符`（例如 `python -c "import secrets; print(secrets.token_urlsafe(24))"`）。没设就不启动 API。
3. 每个请求都要带令牌，两种方式任选：
   - 请求头 `Authorization: Bearer <令牌>`
   - URL 参数 `?token=<令牌>`（`<audio src>` 和 WebSocket 只能用这种）

令牌不对返回 `401`；WebSocket 直接以 1008 关闭。首页 `GET /` 不需要令牌。

## 三个约定

- **一次只说一句**：所有渠道（本机命令行、本机语音、每个客户端）共用一个 Agent，同一时刻只处理一句话。你的请求会排队等前一句说完。
- **谁问的在谁那里响**：客户端发起的对话，语音只推给那个客户端，本机扬声器不播。她主动开口（提醒到点、问候）时本机和所有客户端都会收到。
- **音频是文件 URL**：回复按标点切成几段，每合成好一段就给一个 `/audio/xxx.wav` 的 URL，按顺序播放即可。文件在 `data/audio/`，Amiya 每次启动会清空。

## HTTP 接口

所有响应都是 JSON；出错时是 `{"detail": "人话说明"}`，状态码 400 / 401 / 404 / 503。

| 方法 | 路径 | 用途 |
|---|---|---|
| GET | `/status` | 运行状态 |
| POST | `/chat` | 一问一答（等她说完整句才返回；要边说边听用 WebSocket） |
| POST | `/speak` | 只合成语音，不经过模型 |
| POST | `/transcribe` | 把一段 wav 识别成文字 |
| GET | `/audio/{name}` | 取合成好的 wav |
| GET | `/tools` | 已注册的工具 |
| GET | `/history` | 本次会话的短期记忆 |
| GET | `/memory` | 长期记忆：`?query=` 语义检索，不带则最近 `limit` 条（默认 20） |
| POST | `/memory` | 记一条 |
| DELETE | `/memory/{id}` | 忘掉一条 |
| POST | `/memory/compact` | 立刻归纳压缩 |
| GET | `/documents` | 资料库里的文档 |
| PUT | `/documents/{name}` | 上传一个 txt / md 到收件箱并导入（请求体是文件内容） |
| POST | `/documents/sync` | 同步收件箱目录 |
| DELETE | `/documents/{source}` | 移除一个文档 |
| GET | `/reminders` | 待办的提醒 |
| POST | `/reminders` | 设一个提醒 |
| DELETE | `/reminders/{id}` | 取消一个提醒 |

### GET /status

```json
{"mode": "voice", "started_at": "2026-09-06T20:01:02+08:00", "turn_count": 3,
 "busy": false, "current_task": null, "clients": 1, "tools": 12}
```

`busy` 为真表示她正在回答某一句；`current_task` 是正在调用的工具名。

### POST /chat

请求：`{"text": "明天早上八点提醒我交报告", "audio": true}`。`audio` 为 `false` 时只要文字。

响应：

```json
{"reply": "好的博士，明天早上八点我会提醒您交报告。", "audio": ["/audio/a1b2.wav", "/audio/c3d4.wav"]}
```

HTTP 的一问一答没法中途确认，所以这条通道上**高风险工具一律拒绝**（她会告诉你被拒绝了）。需要确认的操作走 WebSocket。

```bash
curl -X POST http://192.168.1.10:8800/chat -H "Authorization: Bearer 你的令牌" \
     -H "Content-Type: application/json" -d '{"text": "现在几点"}'
```

### POST /speak

请求 `{"text": "博士，晚安。"}`，响应 `{"url": "/audio/xxx.wav"}`。

### POST /transcribe

请求体直接是 wav 文件的内容（`Content-Type: audio/wav`），16 位 PCM，单声道或多声道都行，采样率是 16000 的整数倍（16000 / 32000 / 48000）。
响应 `{"text": "识别出的文字"}`，太短或没有内容时 `text` 为空字符串。语音模型没下载时返回 503。

```bash
curl -X POST http://192.168.1.10:8800/transcribe -H "Authorization: Bearer 你的令牌" \
     -H "Content-Type: audio/wav" --data-binary @录音.wav
```

### GET /audio/{name}

返回 `audio/wav`。只认文件名，不能带路径。浏览器里：`<audio src="http://…/audio/xxx.wav?token=令牌" autoplay>`。

### 记忆、资料、提醒

- `GET /memory?query=咖啡` → `[{"id": 3, "content": "博士喜欢喝咖啡", "kind": "preference", "importance": 0.8, "created_at": "…", "use_count": 2}]`
- `POST /memory` 请求 `{"content": "博士对花生过敏", "kind": "fact", "importance": 0.9}`，`kind` 可选 preference / person / plan / event / fact。响应 `{"message": "已记住 #4：博士对花生过敏"}`（会自动去重，可能返回"已经记得"）。
- `PUT /documents/笔记.md`，请求体是文件内容（utf-8），响应 `{"message": "已导入 笔记.md（5 块）"}`。只认 `configs/memory.yaml` 里 `documents.extensions` 的格式。
- `POST /reminders` 请求 `{"when": "2026-09-07 08:00", "text": "交报告"}`，`when` 必须是这个格式；响应 `{"id": 1, "when": "2026-09-07 08:00", "text": "交报告"}`。到点她会主动开口（见下面的 `proactive` 事件）。

## WebSocket /ws

实时通道：`ws://主机:端口/ws?token=<令牌>&name=<客户端名>`。`name` 可选，出现在终端打印和 `user` 事件里，中文要 URL 编码。
连接后立刻收到一条 `hello`。所有消息都是 JSON 文本，除了"发一段录音"用二进制帧。

### 客户端发给服务端

| 消息 | 含义 |
|---|---|
| `{"type": "say", "text": "你好", "audio": true}` | 说一句话。`audio` 省略等于 true |
| 二进制帧（wav 文件内容） | 说一段录音：服务端先识别成文字（回 `transcript`），再当作一句话处理 |
| `{"type": "confirm_reply", "id": "…", "allow": true}` | 回答危险操作确认 |
| `{"type": "ping"}` | 保活，回 `pong` |

### 服务端发给客户端

| 事件 | 字段 | 说明 |
|---|---|---|
| `hello` | `name`, `mode`, `busy` | 连接成功 |
| `user` | `text`, `source`, `name` | 有人说了一句话。`source` 是 terminal / voice / api；所有客户端都会收到，包括发话的那个 |
| `text` | `piece` | 回复的文字片段，来一点给一点，拼起来就是完整回复 |
| `audio` | `url`, `text` | 一段语音合成好了；只发给发话的客户端。按收到的顺序播 |
| `done` | `reply` | 这一句回答完了（语音已全部合成，不一定播完） |
| `proactive` | `text` | 她主动开口了（提醒到点、问候）。随后会有 `audio` 事件，所有客户端都收到 |
| `emotion` | `value` | 这句话的情绪（开心 / 平静 / 难过 / 惊讶 / 害羞 / 思考，见 `configs/avatar.yaml`），在 `text` 之前到；客户端有形象时据此换表情 |
| `confirm` | `id`, `question`, `timeout` | 她要执行高风险操作，问你可不可以。`timeout` 秒内不回答算拒绝 |
| `transcript` | `text` | 你发的录音识别成了什么；为空表示没听清，不会继续处理 |
| `error` | `message` | 出错了 |
| `pong` | | 回应 ping |

一句话的典型事件顺序：`user` → `emotion` → 若干 `text` → 若干 `audio`（和 `text` 交错）→ `done`。
如果中途要确认工具：`user` → `confirm` →（你回 `confirm_reply`）→ `text` … → `done`。

### 浏览器示例

```html
<script>
const token = "你的令牌";
const ws = new WebSocket(`ws://192.168.1.10:8800/ws?token=${token}&name=${encodeURIComponent("手机")}`);
const queue = [];                      // 音频按顺序播
let playing = false;
function playNext() {
  if (playing || !queue.length) return;
  playing = true;
  const audio = new Audio(`http://192.168.1.10:8800${queue.shift()}?token=${token}`);
  audio.onended = () => { playing = false; playNext(); };
  audio.play();
}
ws.onmessage = (e) => {
  const event = JSON.parse(e.data);
  if (event.type === "text") document.body.append(event.piece);
  if (event.type === "audio") { queue.push(event.url); playNext(); }
  if (event.type === "confirm") ws.send(JSON.stringify({type: "confirm_reply", id: event.id, allow: confirm(event.question)}));
  if (event.type === "proactive") document.body.append("\n阿米娅：" + event.text);
};
ws.onopen = () => ws.send(JSON.stringify({type: "say", text: "你好"}));
// 发录音：录成 16 kHz 16 位 PCM 的 wav 后 ws.send(blob)
</script>
```

### Python 示例

```python
import asyncio, json, websockets   # pip install websockets

async def main():
    async with websockets.connect("ws://192.168.1.10:8800/ws?token=你的令牌&name=pc") as ws:
        print(await ws.recv())                                    # hello
        await ws.send(json.dumps({"type": "say", "text": "现在几点", "audio": False}))
        while True:
            event = json.loads(await ws.recv())
            print(event)
            if event["type"] == "done":
                break

asyncio.run(main())
```

## 安全边界

- 令牌是唯一的门。别把它写进网页源码放到公网上；只在自家局域网用，或者放在 VPN / 反向代理（带 HTTPS）后面。
- 客户端能做的和坐在电脑前一样多：调工具、读写她的工作目录、删记忆。高风险工具仍然要确认（WebSocket 上弹给发起的客户端；HTTP 一律拒绝）。
- `/audio` 只认文件名，取不到 `data/audio/` 之外的文件；`/documents` 上传只写进收件箱，只认配置里允许的后缀。
