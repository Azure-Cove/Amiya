# Amiya · 多轮语音 Agent

Amiya 支持连续语音对话、跨会话记忆和工具调用。你可以让它回忆上次讨论的内容，再把待办事项写进工作区。模型生成下一句话时，上一句已经可以开始播放。

**[观看演示 · 1 分 41 秒](https://raw.githubusercontent.com/Azure-Cove/Amiya/main/docs/amiya-demo.mp4)**　[核心特性](#核心特性)　[系统架构](#系统架构)　[快速开始](#快速开始)　[API 文档](docs/API.md)　[开发笔记](docs/DEVELOPMENT.md)

[![Amiya 语音演示，回忆过往对话](docs/amiya-preview.jpg)](https://raw.githubusercontent.com/Azure-Cove/Amiya/main/docs/amiya-demo.mp4)

[演示文件](docs/amiya-demo.mp4)保留了原始对话和响应等待时间。右侧为后期添加的字幕。**00:41** 回忆过往对话，**01:07** 请求创建备忘录。

## 核心特性

- **流式语音**　SenseVoice 在本地识别语音。模型输出按标点切段，两个 asyncio 队列分别缓存待合成文本和待播放音频。播放上一段时，GPT-SoVITS 已在合成下一段。
- **工具调度**　内置工具和 MCP 工具共用权限检查与执行超时逻辑。WebSocket 接收循环与对话任务分开运行，等待授权时仍可接收确认消息，超时则拒绝调用。
- **记忆与文档检索**　结合 BM25 和向量检索召回相关内容。文档按 Markdown 小节切分并保留标题。写入长期记忆时，先用相似度筛选候选，再由模型判断边界样本是否描述同一事实。
- **多轮回归测试**　用模拟模型连续发起工具调用，逐轮检查工具选择、结果回传和消息顺序，并验证达到轮数上限后对话能否终止。

## 系统架构

```mermaid
flowchart TD
    A["命令行 / 本机语音"] --> C["Conversation"]
    B["FastAPI / WebSocket"] --> C
    C --> R["AgentRuntime"]
    M["记忆与文档检索<br/>SQLite · BM25 · 向量"] -->|相关上下文| R
    R -->|消息与工具定义| L["大语言模型"]
    L -->|工具请求| D["工具分发<br/>权限校验与超时控制"]
    D --> T["内置工具 / MCP 工具"]
    T -->|执行结果| R
    L -->|流式回复| S["按标点切段 · 文本队列"]
    S --> V["GPT-SoVITS · 音频队列"]
    V --> O["本机播放 / WebSocket 推送音频 URL"]
```

一次问答从 [Conversation.respond()](src/amiya/conversation.py) 开始。模型请求工具时，[AgentRuntime](src/amiya/agent/runtime.py) 将执行结果写回本轮消息，再请求模型继续回答。模型返回文字时，[SpeechStream](src/amiya/audio/speech_stream.py) 开始切段，首段合成完成即可播放。

## 两个实测案例

| 问题 | 改动与观察 |
| --- | --- |
| 短句合成耗时长 | 在 Mac mini M4 上测试同一句 7 字短句，关闭并行推理后，合成耗时从 13.8 秒降至 6.3 秒。再将采样步数从 16 降至 8，耗时降至 4.2 秒。此处只计语音合成时间。 |
| 高相似度的记忆可能描述不同事实 | 在标定样本中，同义改写的余弦相似度为 0.83–0.94，同主题不同事实为 0.64–0.87。两组区间重叠，因此对边界样本追加模型判别，决定合并还是分别保留。 |

复测可使用[语音测速脚本](scripts/bench_tts.py)和[记忆标定脚本](scripts/calibrate_memory.py)。结果受设备、模型和输入样本影响。

## 快速开始

### 1. 安装与测试

建议使用 Python 3.11 和独立虚拟环境。在项目根目录运行以下命令。这里的两组测试使用模拟模型和语音组件，无需 API 密钥或语音权重。

```bash
python -m pip install -r requirements.txt pytest
python -m pytest -q tests/test_agent.py tests/test_api.py
```

### 2. 运行语音对话

1. 将 [`.env.example`](.env.example) 复制为 `.env`，在本地填写 `SILICONFLOW_API_KEY`。如无需远程客户端，留空 `AMIYA_API_TOKEN`。
2. 将 [GSVI 推理特化包](https://github.com/AI-Hobbyist/GPT-SoVITS-Inference) 和自行准备的语音模型放在 `GPT-SoVITS-Inference/`，或在 [app.yaml](configs/app.yaml) 设置实际路径。确认 [models.yaml](configs/models.yaml) 的模型名称与本地配置一致。
3. 下载语音识别模型并启动。默认按住空格说话，松开后识别。用 Ctrl+C 退出。

```bash
python scripts/download_voice_models.py
python scripts/launch.py
```

如只需要文字对话，可在 `configs/app.yaml` 设置 `mode: cli` 和 `speak_replies: false`，在 `configs/proactive.yaml` 关闭主动发言，然后运行 `python scripts/launch.py --no-gsvi`。

### 3. 可选功能

| 功能 | 配置入口 |
| --- | --- |
| 文档检索 | 将 TXT 或 Markdown 文件放进 `data/documents/`，启动后输入 `/docs` 查看。 |
| 远程对话 | 在本地设置 `AMIYA_API_TOKEN`。仅本机使用时将 `api.host` 改为 `127.0.0.1`。详见 [HTTP 与 WebSocket 接口](docs/API.md)。 |
| 外部工具 | 在 [mcp_servers.json](configs/mcp_servers.json) 配置 MCP 服务器。仓库附带[最小示例](tests/mcp_echo_server.py)。 |
| 虚拟形象 | 在 VTube Studio 中导入自己的 Live2D 模型并启用插件 API。表情和口型参数见 [avatar.yaml](configs/avatar.yaml)。 |

## 数据与模型

语音识别、语音合成和记忆存储默认在本机运行。对话与向量嵌入调用硅基流动 API，提问、相关记忆和检索到的文档片段可能随请求发送给模型服务。请勿导入敏感资料或提交本地密钥、对话记录和运行日志。

语音合成基于 [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS)。仓库不包含模型权重或 Live2D 模型。阿米娅属于鹰角网络的《明日方舟》，本项目为非官方、非商业同人作品。
