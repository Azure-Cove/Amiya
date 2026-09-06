# Amiya 语音助手

以本地部署、持续陪伴和可扩展工具能力为核心的智能语音 Agent。
本地常驻运行 GSVI/GPT-SoVITS 提供阿米娅语音；
大模型与文本嵌入使用硅基流动（`Qwen/Qwen3.6-27B` / `Qwen/Qwen3-Embedding-8B`）。

## 快速开始

```bash
pip install -r requirements.txt
cp .env.example .env          # Windows 用 copy；然后把硅基流动 API key 填进 .env
python scripts/check_services.py   # 检查硅基流动和 GSVI 是否都能连上
bash scripts/start.sh         # macOS / Linux；Windows 用 scripts\start.bat
```

启动后进入命令行对话模式，输入文字即可对话，`/help` 查看命令。
默认会把回复送到 GSVI 合成成阿米娅的语音并播放（`configs/app.yaml` 里 `speak_replies` 可关闭）。

## 当前完成度

| 模块 | 状态 | 说明 |
|---|---|---|
| `config.py` | 可用 | 读取 `configs/` 与 `.env`，组装成一个 `Settings` 对象 |
| `llm/` | 可用 | 硅基流动 chat + embedding 客户端，已预留工具调用（tool_calls）字段 |
| `audio/tts.py` `audio/player.py` | 可用 | GSVI 语音合成 + 本机播放（sounddevice，跨平台） |
| `audio/recorder.py` `wake_word.py` `vad.py` `asr.py` | 接口 | 只定义了输入输出约定，由你自行实现和训练模型 |
| `audio/pipeline.py` `audio/speech_stream.py` | 可用（输入侧依赖上面四个接口） | 唤醒 → 录音 → 识别 的线性流程；生成 → 合成 → 播放 的三级流水线 |
| `agent/` | 最简可用 | 一次输入 → 组装上下文 → 流式调模型、边生成边产出 → 记录历史；工具调用循环留 TODO |
| `memory/` | 短期可用，长期骨架 | 短期记忆是内存里的列表；长期记忆/检索/归纳只有接口 |
| `tools/` `mcp/` `proactive/` `events/` `api/` | 骨架 | 类与方法签名、职责说明、TODO |
| `cli.py` | 可用 | 命令行文字对话循环 |

## 怎么读这套代码

**入口**：`src/amiya/main.py`。它只做一件事：把各个模块创建出来、互相接上，然后启动命令行或语音循环。
想了解某个模块，从 `main.py` 里找到它被创建的那一行，再点进去看。

**一次对话的路径**：
`cli.py` 读到一行输入 → `agent/runtime.py` 的 `handle_input()` →
`agent/context.py` 拼出发给模型的消息列表 → `llm/siliconflow.py` 流式发请求，模型每出几个字就往回送 →
`cli.py` 立刻打印这几个字，并喂给 `audio/speech_stream.py` → 它攒到一个标点就切一段，
交给 `audio/tts.py` 合成、`audio/player.py` 播放 → 整段回复结束后写进 `memory/short_term.py`。

**关于 async / await**：整个项目统一采用 asyncio，规则只有三条：

1. 凡是走网络的函数（调模型、调 TTS、将来的 MCP）都是 `async def`，调用时写 `await`。
   读代码时把 `await xxx()` 当成普通函数调用即可：程序会在这里等结果，然后继续往下走。
2. 凡是操作本机键盘、麦克风、扬声器的代码都是普通同步函数（方便你用任何库实现）。
   调用它们的地方用 `await asyncio.to_thread(函数, 参数)` 包一层，意思是"放到一个线程里跑，等它结束"。
   这样在等待录音或键盘输入时，事件循环不会被卡死，将来主动行为引擎才能在后台运行。
3. 真正"同时做几件事"的地方目前只有一处：`audio/speech_stream.py`。
   它是一条三级流水线：模型生成文字、语音合成、播放，三步同时进行，段与段之间用 `asyncio.Queue` 传递。
   `asyncio.create_task(...)` 启动的两个后台任务分别负责"取一段文字去合成"和"取一个文件去播放"，
   `finish()` 等它们都结束。合成一次只做一段（GSVI 服务端是串行的，实测并发请求只会更慢）。
   将来 `main.py` 启动主动行为引擎时会是第二处，到时候单独说明。

**音频格式约定**（`configs/audio.yaml`）：16 kHz、单声道、16 位整数。
一"帧"是 `frame_ms` 毫秒的采样，类型为 `numpy.ndarray`，`dtype=int16`，形状 `(采样点数,)`。
录音、唤醒、VAD、ASR 四个组件之间只传这种帧，互相不知道对方怎么实现。

**跨平台约定**：路径一律用 `pathlib.Path` 拼接，读写文本文件显式 `encoding="utf-8"`，
不调用任何平台特有的命令或模块；需要操作硬件时选有 Linux 支持的 Python 包（如 sounddevice）。

## 目录

```
configs/          配置与提示词
docs/             GSVI 接口文档
GPT-SoVITS-Inference/   本地部署的 GSVI 整合包与阿米娅模型（不提交，见 .gitignore）
src/amiya/        代码（见上表）
scripts/          启动与检查脚本
tests/            测试
data/  logs/      运行时数据与日志（不提交）
```
