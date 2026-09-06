# Amiya

一个初学者亲手搭建的语音陪伴 Agent，也是一份边做边学的教学示例。

角色是《明日方舟》里的阿米娅。目标不是做一个"能说话的聊天程序"，而是让她真正"在"这里：
听得到、记得住、会用工具、偶尔主动开口，而且所有东西都跑在自己的机器上。

这是非官方、非商业的同人项目。代码里的每一个决定都尽量写清楚"为什么"，
因为它首先是写给正在学习 Agent 开发的人看的，其次才是给阿米娅用的。

## 这个项目想教什么

一个完整的 Agent 由哪些部分组成，它们怎么接在一起，以及每一部分最朴素的写法是什么样的。
不追求技术展示，追求的是**读得懂、改得动、测得出**：

- **线性**：一个函数从头到尾讲完一件事，不为了"复用"提前拆碎。
- **一个文件一件事**：想了解某个能力，打开对应的那个文件就够了。
- **用测量做决定**：每一处优化都有数据，写在下面"踩过的坑"里，猜测不算数。
- **接口先行**：还没实现的模块也先定好输入输出，后来的人（包括未来的自己）知道往哪填。

## 一次对话是怎么发生的

```mermaid
flowchart LR
    U["博士输入一句话"] --> C["cli.py"]
    C --> R["agent/runtime.py<br/>handle_input()"]
    R --> X["agent/context.py<br/>拼出消息列表"]
    X --> L["llm/siliconflow.py<br/>流式请求模型"]
    L -- "每出几个字" --> C
    C -- "feed()" --> S["audio/speech_stream.py<br/>攒到标点就切一段"]
    S --> T["audio/tts.py<br/>GSVI 合成"]
    T --> P["audio/player.py<br/>播放"]
    R -- "整段结束" --> M["memory/short_term.py"]
```

读代码建议按这条路走一遍，从 [`src/amiya/main.py`](src/amiya/main.py) 开始。
它只做一件事：把各个模块创建出来、互相接上、启动主循环。每个模块在那里只出现一次，想看谁就从那一行点进去。

第二遍可以把 `configs/app.yaml` 里的 `log_level` 改成 `DEBUG`，看着 `logs/amiya.log` 再跑一次。

## 每个模块对应一个概念

| 模块 | 你会在这里看到 | 状态 |
|---|---|---|
| `config.py` | 配置只在一处读进内存，其余模块只接收对象，不碰文件 | 可用 |
| `llm/` | OpenAI 兼容接口长什么样；SSE 流式响应怎么逐行解析；工具调用（tool_calls）的数据结构 | 可用 |
| `agent/` | Agent 主循环：组装上下文、流式调模型、工具调用循环（有上限）、记录 | 可用 |
| `audio/speech_stream.py` | asyncio 流水线：两个队列、两个后台任务，生成、合成、播放三步同时进行 | 可用 |
| `audio/tts.py` `player.py` | 调一个本地推理服务；跨平台播放音频 | 可用 |
| `audio/recorder.py` `wake_word.py` `vad.py` `asr.py` | 四个组件只通过音频帧交流：sounddevice 录音、sherpa-onnx 关键词检测做唤醒（拼音定义，免训练）、Silero VAD、SenseVoice 离线识别；以后可换成自己训练的模型 | 可用 |
| `memory/` | 短期与长期记忆的分工；向量检索最朴素的写法（SQLite 存向量、numpy 算余弦）加一路 BM25 关键词（`keywords.py`，人名数字编号靠它）；写入去重；后台提取；文档资料库与记忆分开存、分开注入；退出时写会话摘要、归纳压缩（删过期计划、合并相似记忆） | 可用 |
| `tools/` | 工具注册、唯一出入口的分发器、三档权限判定、沙箱内核（`utils/security.py`）、第一批内置工具 | 可用 |
| `mcp/` | MCP 是什么；客户端的生命周期（AsyncExitStack 把 async with 开着）；MCP 工具到内部 Tool 只差一层薄适配 | 可用 |
| `proactive/` | 让她主动开口：触发器（提醒到点、固定时刻问候）、打扰策略（安静时段、冷却、当日上限、对话中不插话）、内容全由模型生成；`tools/builtins/reminders.py` 是提醒簿 | 可用 |
| `avatar/` | 虚拟形象：通过 VTube Studio 的插件接口驱动 Live2D 模型。表情用标准面捕参数拼（`configs/avatar.yaml`），口型按播放音量注入，模型在回复开头标情绪（`emotion.py` 过滤掉不念）；`scripts/vtube_check.py` 联调 | 可用 |
| `api/` `conversation.py` | 把能力暴露给其他设备：令牌鉴权的 HTTP 接口 + WebSocket 事件流（文字片段、音频 URL、确认、主动发言）；`conversation.py` 是命令行、本机语音、远端客户端共用的一次问答入口。接口说明见 `docs/API.md` | 可用 |

## 关于 async 的三条规则

整个项目统一用 asyncio。读代码时只需要记住：

1. 走网络的函数都是 `async def`，调用时写 `await`。把 `await xxx()` 当成普通函数调用即可：程序在这里等结果，然后继续往下走。
2. 操作键盘、麦克风、扬声器的代码是普通同步函数，方便用任何库实现。调用处用 `await asyncio.to_thread(函数, 参数)` 包一层，意思是"放到线程里跑，等它结束"，这样事件循环不会被卡死。
3. 真正"同时做几件事"的地方有两处。一是 `audio/speech_stream.py`：`asyncio.create_task(...)` 启动的两个后台任务分别负责"取一段文字去合成"和"取一个文件去播放"，段与段之间用 `asyncio.Queue` 传递，`finish()` 等它们都结束。二是 `memory/manager.py`：每轮对话结束后，长期记忆的提取用 `asyncio.create_task` 放到后台，博士不用等这次额外的模型调用；退出前 `wait_background()` 等它们写完。三是 `proactive/engine.py`：`main.py` 用 `asyncio.create_task(engine.run_forever())` 把主动行为引擎放到后台，它每隔几十秒醒一次看有没有该说的话。她主动开口和回答博士共用 `VoicePipeline.speaking` 这把 `asyncio.Lock`，同一时刻只有一段话在念，两边不会撞车。四是 `api/server.py`：uvicorn 用 `asyncio.create_task(server.serve())` 和主循环跑在同一个事件循环里，每个客户端一条 WebSocket，发送走队列 + 一个发送任务，每句话单独开任务处理，接收循环不停，这样对话进行中还能收到客户端对危险操作的确认。五是 `avatar/puppeteer.py`：注入给 VTube Studio 的参数一秒就失效，所以一个后台任务每秒二十次把"当前情绪 + 当前口型"发过去。

## 两个约定

**音频格式**（`configs/audio.yaml`）：16 kHz、单声道、16 位整数。一"帧"是 `frame_ms` 毫秒（32 毫秒，Silero VAD 的要求）的采样，
类型 `numpy.ndarray`、`dtype=int16`、形状 `(采样点数,)`。录音、唤醒、VAD、ASR 之间只传这种帧。

**跨平台**：路径一律 `pathlib.Path`，读写文本显式 `encoding="utf-8"`，不用平台特有的模块；
操作硬件选有 Linux 支持的包（如 sounddevice）。项目之后会迁到 Linux。

## 踩过的坑与实测数据

这些是做的过程中真实量出来的，每一条都改变了一个决定。

| 现象 | 原因 | 处理 |
|---|---|---|
| Mac mini（M4，MPS）上 7 个字要合成 13.8 秒 | GSVI 默认开着 `parallel_infer`，它是给 CUDA 设计的批处理，在 Mac 上反而慢一倍 | 关掉后 6.3 秒；再把 v4 的 `sample_steps` 从 16 降到 8，4.2 秒 |
| 同时向 GSVI 发 3 个请求，总时间不变，第一段反而更晚 | 服务端串行处理 | 合成并发度固定为 1，只让"生成、合成、播放"三者之间并发 |
| 等模型整段生成完再合成，首次出声要 6 秒多 | 模型第一个可合成的片段其实 0.3 秒就到了 | 改用流式输出，攒到标点就送去合成，首次出声降到第一段的合成时间 |
| 换到 RTX 4060 后短句仍要 3.7 秒，与句子长短无关 | 整合包每次请求都重新加载 GPT 权重并重新合并 LoRA，固定多花 3 秒 | 给 `tools/my_infer.py` 打补丁：权重路径没变就跳过加载 |
| 模型"说做了"但没调用工具 | 短期记忆只存了叙述文字，模型从历史里学会了用嘴完成操作 | 短期记忆按轮保存，连带 tool_calls 和工具结果一起存 |
| 记忆去重的阈值是拍脑袋定的 | 用真实嵌入标定：同义改写 0.83~0.94，同一话题不同事实 0.64~0.87，两者重叠；无关句子的底线也有 0.5 | 相似度只筛候选，是否同一件事交给模型判断；检索阈值提到 0.5。脚本在 `scripts/calibrate_memory.py` |
| 关键词检索把无关的块顶到前面 | 第一版按名次融合（RRF）：向量分不出两块时靠名次打平，关键词得分归一化又用了 tf→∞ 的上限，满命中只有 0.44 | 改成得分相加：关键词得分按“每个词在平均长度的文本里出现一次”归一到 0~1，乘权重加到相似度上；虚词不算词，库里没有的词不参与 |
| 文档 RAG 一次都没命中 | 200 字的文档被当成一整块，三个话题混在一起，向量被稀释，相关问题只有 0.40~0.49，和无关问题（0.42）分不开 | Markdown 标题作为硬边界、块长 250、每块带小节标题；拆开后相关问题 0.59~0.64 |

对应的测速脚本在 `scripts/bench_tts.py`，换机器或换参数后跑一遍就能对比。

## 待完成清单

已完成的部分见上面的模块表。按优先级排的待办：

1. **网页端**：基于 `docs/API.md` 的 WebSocket 协议做只有文字和音频的最简网页（手机按住说话发录音），再做成 PWA。
2. **虚拟形象的后续**：本机 VTube Studio 版已能动（口型、六种表情）；待做：情绪标签同时驱动 GSVI 情感、思考中和在听的状态动作、网页端用 pixi-live2d-display 自己渲染同一个模型。
3. **打断**：阿米娅说话时博士开口，她要停下；按住说话模式下就是"按下键即打断"。
4. **语音输入的后期任务**：pdf / docx 导入；自研唤醒词模型，接回 `wake_listener.py`。
5. **部署**：正式的 Linux 部署与 Mac mini 常驻方案；Amiya 作为 MCP 服务器暴露给别的应用。

## 目录

```
configs/                 配置与提示词（人设在 prompts/amiya_persona.md）
docs/                    API.md（Amiya 自身接口）与 GSVI 接口文档
src/amiya/               代码，见上面的模块表
scripts/                 一键启动器、检查服务、测速
tests/                   每个模块的测试，用假组件验证流程，不联网
GPT-SoVITS-Inference/    本地部署的 GSVI 整合包与阿米娅模型，不提交
data/  logs/             运行时数据与日志，不提交
```

## 运行

一次性准备：装 `requirements.txt`，把 `.env.example` 复制为 `.env` 填入硅基流动的密钥，
把 GSVI 整合包放在 `GPT-SoVITS-Inference/`（或在 `configs/app.yaml` 的 `gsvi` 段改成实际路径）。

之后每次只需要：

```bash
python scripts/launch.py        # GSVI 没在跑就先拉起它并等待就绪，然后启动 Amiya
```

想让她读你的资料：把 txt 或 md 放进 `data/documents/`，启动时自动导入，对话时相关段落会作为"相关资料"注入；`/docs` 查看。

想用语音：先 `python scripts/download_voice_models.py` 下载三个模型（约 1 GB），把 `configs/app.yaml` 的 `mode` 改成 `voice`。默认是按住说话：按住空格说话，松开结束，识别后交给她（键可以在 `configs/audio.yaml` 的 `push_to_talk_key` 里改）。`configs/audio.yaml` 里 `listen_mode` 改成 `wake` 则改为说"阿米娅"唤醒（可以一口气说"阿米娅，现在几点了"，停顿她会应"我在"），但关键词模型对真人声音实测不可靠，暂不作为默认。
第一次用先跑 `python scripts/voice_check.py`：实时显示麦克风音量、人声、唤醒命中，用 `--list` / `--device` 选对麦克风，`--save` 存下你的录音后用 `--sweep` 扫描出适合你声音的 `kws.score` / `kws.threshold`，`--listen` 跑真实的唤醒加识别看她听到了什么。

想让检索更准：`pip install jieba`（没装也能跑，关键词按两字切分，精度差一些）。人名、数字、编号这类问题靠关键词这一路命中，追问的短句会沿用上一轮的话题和资料。退出时她会写一条“上次聊到哪”的会话摘要，下次启动第一句就知道；本次聊满 10 轮还会顺便整理记忆（删过期的计划和事件、合并相似记忆），也可以随时 `/memory compact`。

想让她主动开口：默认已开启，`configs/proactive.yaml` 里定了两个问候时刻（早 8:30、晚 22:30）、安静时段 23:00 到 8:00、两次主动发言至少隔 30 分钟、一天最多 8 次；把 `enabled` 改成 `false` 就完全安静。对她说"明天早上八点提醒我交报告"，她会调用 set_reminder 记下来，到点主动说；`/reminders` 查看待办的提醒，文件在 `data/state/reminders.json`。提醒不受安静时段和次数限制，但她正在回答你时不会插话。

想在手机或别的电脑上和她说话：`pip install fastapi "uvicorn[standard]"`，在 `.env` 里设一串 `AMIYA_API_TOKEN`，启动后终端会打印服务地址；浏览器打开 `http://电脑IP:8800/docs` 能直接试 HTTP 接口，实时对话走 WebSocket，协议和示例见 [docs/API.md](docs/API.md)。

想让她有脸：装 VTube Studio（Steam，免费），导入一个 Live2D 模型，设置里打开 API（端口 8001），启动 Amiya 时她会自动连上（首次弹窗点允许）。`python scripts/vtube_check.py --emotions` 轮流演一遍表情，不像就改 `configs/avatar.yaml` 里的数字。

想接外部工具：在 `configs/mcp_servers.json` 里加一个 MCP 服务器，启动时自动连接并注册它的工具；`/mcp` 查看状态。项目自带一个最小示例服务器 `tests/mcp_echo_server.py`，默认启用，用来演示。

Windows 可以双击 `scripts/start.bat`。其他用法：`--gsvi-only` 只启动语音服务，`--no-gsvi` 跳过语音服务检查，
`--stop-gsvi` 停止由它启动的 GSVI。`python scripts/check_services.py` 可以单独检查两个外部服务是否就绪。

## 依赖与致谢

- 语音：[GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) 与 [GSVI 推理特化包](https://github.com/AI-Hobbyist/GPT-SoVITS-Inference)
- 模型：硅基流动上的 `Qwen/Qwen3.6-27B` 与 `Qwen/Qwen3-Embedding-8B`
- 阿米娅属于鹰角网络的《明日方舟》，本项目为非官方、非商业的同人作品
