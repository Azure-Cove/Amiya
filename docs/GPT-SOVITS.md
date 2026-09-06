# 语音合成服务 API 文档

> 根据服务导出的 OpenAPI 3.1.0 定义整理。文档版本：0.1.0。

## 1. 接入说明

### 1.1 服务地址

原始 OpenAPI 文件未声明 `servers`。以下示例假设服务在本机 `8000` 端口运行：

```bash
BASE_URL="http://127.0.0.1:8000"
```

请根据实际部署地址替换。

### 1.2 请求格式

- 常规 POST 接口：`Content-Type: application/json`
- 文件上传接口：`Content-Type: multipart/form-data`
- 路径参数（如 `{version}`）必须经过 URL 编码
- OpenAPI 未声明统一鉴权方式；部分请求体包含 `app_key`，是否用于鉴权以服务端实现为准

### 1.3 响应说明

原始 OpenAPI 仅声明成功状态码为 `200`，但未定义成功响应的数据结构和实际媒体类型。因此本文不虚构返回字段；JSON、音频流或文件下载的具体格式，请以实际服务返回为准。

带参数校验的接口可能返回 `422 Validation Error`，格式见[错误响应](#8-错误响应)。

## 2. 接口总览

| 分组 | 方法 | 路径 | 功能 |
|---|---|---|---|
| 基础信息 | GET | `/api` | 获取 API 根信息 |
| 基础信息 | GET | `/version` | 获取服务版本信息 |
| 模型与模板 | GET | `/template/{version}` | 获取指定版本的模板信息 |
| 模型与模板 | GET | `/models/{version}` | 获取指定版本的说话人/模型列表 |
| 模型与模板 | GET | `/classic_model_list/{version}` | 获取指定版本的经典模型列表 |
| 模型与模板 | GET | `/check_model/{version}` | 检查指定版本模型状态 |
| 模型与模板 | POST | `/install_model` | 安装模型 |
| 模型与模板 | POST | `/delete_model` | 删除模型 |
| 语音推理 | POST | `/infer_single` | 单一情感语音推理 |
| 语音推理 | POST | `/infer_multi` | 多段/复合内容语音推理 |
| 语音推理 | POST | `/infer_classic` | 经典模式语音推理 |
| OpenAI 兼容 | GET | `/v1/models` | 获取 OpenAI 兼容模型列表 |
| OpenAI 兼容 | POST | `/v1/audio/speech` | OpenAI 兼容语音合成 |
| 文件管理 | POST | `/upload` | 上传文件 |
| 文件管理 | GET | `/outputs/{result_path}` | 下载输出文件 |
| 服务管理 | POST | `/shutdown` | 关闭服务 |

## 3. 基础信息接口

### 3.1 获取 API 根信息

`GET /api`

无需参数。

```bash
curl "$BASE_URL/api"
```

### 3.2 获取版本信息

`GET /version`

无需参数。

```bash
curl "$BASE_URL/version"
```

## 4. 模型与模板接口

### 4.1 获取版本模板

`GET /template/{version}`

| 参数 | 位置 | 类型 | 必填 | 说明 |
|---|---|---:|:---:|---|
| `version` | path | string | 是 | 服务/模型版本，例如 `v4` |

```bash
curl "$BASE_URL/template/v4"
```

### 4.2 获取说话人/模型列表

`GET /models/{version}`

| 参数 | 位置 | 类型 | 必填 | 说明 |
|---|---|---:|:---:|---|
| `version` | path | string | 是 | 服务/模型版本，例如 `v4` |

```bash
curl "$BASE_URL/models/v4"
```

### 4.3 获取经典模型列表

`GET /classic_model_list/{version}`

| 参数 | 位置 | 类型 | 必填 | 说明 |
|---|---|---:|:---:|---|
| `version` | path | string | 是 | 服务/模型版本，例如 `v4` |

```bash
curl "$BASE_URL/classic_model_list/v4"
```

### 4.4 检查模型

`GET /check_model/{version}`

| 参数 | 位置 | 类型 | 必填 | 说明 |
|---|---|---:|:---:|---|
| `version` | path | string | 是 | 待检查的版本，例如 `v4` |

```bash
curl "$BASE_URL/check_model/v4"
```

> 原始定义只接收路径参数 `version`；未声明通过该接口指定 `category`、`language` 或 `model_name`。

### 4.5 安装模型

`POST /install_model`

请求体：[`installModel`](#61-installmodel)

```bash
curl -X POST "$BASE_URL/install_model" \
  -H "Content-Type: application/json" \
  -d '{
    "version": "v4",
    "category": "",
    "language": "",
    "model_name": "example-model",
    "dl_url": "https://example.com/model.zip"
  }'
```

### 4.6 删除模型

`POST /delete_model`

请求体：[`checkModelInstalled`](#62-checkmodelinstalled)

```bash
curl -X POST "$BASE_URL/delete_model" \
  -H "Content-Type: application/json" \
  -d '{
    "version": "v4",
    "category": "",
    "language": "",
    "model_name": "example-model"
  }'
```

## 5. 语音推理接口

### 5.1 单一情感语音推理

`POST /infer_single`

请求体：[`inferWithEmotions`](#63-inferwithemotions)

```bash
curl -X POST "$BASE_URL/infer_single" \
  -H "Content-Type: application/json" \
  -d '{
    "version": "v4",
    "model_name": "example-model",
    "emotion": "默认",
    "text": "你好，这是一段语音合成测试。",
    "text_lang": "中文",
    "prompt_text_lang": "中文",
    "media_type": "wav"
  }' \
  --output result.wav
```

> `--output result.wav` 仅适用于接口直接返回音频数据的情况；OpenAPI 本身未声明实际响应媒体类型。

### 5.2 多段/复合内容语音推理

`POST /infer_multi`

请求体：[`inferWithMulti`](#64-inferwithmulti)

```bash
curl -X POST "$BASE_URL/infer_multi" \
  -H "Content-Type: application/json" \
  -d '{
    "content": "待合成的多段或复合内容",
    "media_type": "wav",
    "top_k": 10,
    "top_p": 1,
    "temperature": 1
  }' \
  --output result.wav
```

`content` 的内部结构未在 OpenAPI 中进一步定义，目前只能确定其类型为字符串。

### 5.3 经典模式语音推理

`POST /infer_classic`

请求体：[`inferWithClassic`](#65-inferwithclassic)

```bash
curl -X POST "$BASE_URL/infer_classic" \
  -H "Content-Type: application/json" \
  -d '{
    "version": "v4",
    "gpt_model_name": "example-gpt-model",
    "sovits_model_name": "example-sovits-model",
    "ref_audio_path": "/path/to/reference.wav",
    "prompt_text": "参考音频对应的文本",
    "prompt_text_lang": "中文",
    "text": "你好，这是一段经典模式语音合成测试。",
    "text_lang": "中文",
    "media_type": "wav"
  }' \
  --output result.wav
```

### 5.4 获取 OpenAI 兼容模型列表

`GET /v1/models`

无需参数。

```bash
curl "$BASE_URL/v1/models"
```

### 5.5 OpenAI 兼容语音合成

`POST /v1/audio/speech`

请求体：[`openaiLikeInfer`](#66-openailikeinfer)

```bash
curl -X POST "$BASE_URL/v1/audio/speech" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "example-model",
    "input": "你好，这是一段 OpenAI 兼容接口测试。",
    "voice": "example-voice",
    "response_format": "mp3",
    "speed": 1,
    "other_params": {
      "text_lang": "中英混合",
      "prompt_lang": "中文",
      "emotion": "默认"
    }
  }' \
  --output speech.mp3
```

> 此路径与 OpenAI Speech API 的命名兼容，但可用的 `model`、`voice` 和格式取值范围未在原始 OpenAPI 中声明。

## 6. 请求数据模型

OpenAPI 中除上传文件和关机密码外，其余请求体字段均未标记为必填，并为多数参数提供了默认值。业务调用时仍应提供模型、文本、语言等核心信息，空字符串虽然可能通过参数校验，但不保证能够完成推理。

### 6.1 `installModel`

| 字段 | 类型 | 默认值 | 说明 |
|---|---:|---|---|
| `version` | string | `"v4"` | 模型版本 |
| `category` | string | `""` | 模型分类 |
| `language` | string | `""` | 模型语言 |
| `model_name` | string | `""` | 模型名称 |
| `dl_url` | string | `""` | 模型下载地址 |

### 6.2 `checkModelInstalled`

| 字段 | 类型 | 默认值 | 说明 |
|---|---:|---|---|
| `version` | string | `"v4"` | 模型版本 |
| `category` | string | `""` | 模型分类 |
| `language` | string | `""` | 模型语言 |
| `model_name` | string | `""` | 模型名称 |

### 6.3 `inferWithEmotions`

| 字段 | 类型 | 默认值 | 说明 |
|---|---:|---|---|
| `app_key` | string | `""` | 应用标识或密钥，具体用途由服务端决定 |
| `dl_url` | string | `""` | 下载地址，具体用途由服务端决定 |
| `version` | string | `"v4"` | 模型版本 |
| `model_name` | string | `""` | 模型/说话人名称 |
| `prompt_text_lang` | string | `""` | 提示文本语言 |
| `emotion` | string | `""` | 情感标签 |
| `text` | string | `""` | 待合成文本 |
| `text_lang` | string | `""` | 待合成文本语言 |
| `top_k` | integer | `10` | Top-K 采样参数 |
| `top_p` | number | `1` | Top-P 采样参数 |
| `temperature` | number | `1` | 采样温度 |
| `text_split_method` | string | `"按标点符号切"` | 文本切分方式 |
| `batch_size` | integer | `1` | 推理批大小 |
| `batch_threshold` | number | `0.75` | 批处理阈值 |
| `split_bucket` | boolean | `true` | 是否启用分桶 |
| `speed_facter` | number | `1` | 语速因子；字段名按原始 API 保留 |
| `fragment_interval` | number | `0.3` | 音频片段间隔 |
| `media_type` | string | `"wav"` | 输出媒体格式 |
| `parallel_infer` | boolean | `true` | 是否并行推理 |
| `repetition_penalty` | number | `1.35` | 重复惩罚系数 |
| `seed` | integer | `-1` | 随机种子；`-1` 的具体语义以实现为准 |
| `sample_steps` | integer | `16` | 采样步数 |
| `if_sr` | boolean | `false` | 是否启用超分辨率等后处理；具体语义以实现为准 |

### 6.4 `inferWithMulti`

| 字段 | 类型 | 默认值 | 说明 |
|---|---:|---|---|
| `app_key` | string | `""` | 应用标识或密钥，具体用途由服务端决定 |
| `dl_url` | string | `""` | 下载地址，具体用途由服务端决定 |
| `content` | string | `""` | 多段/复合推理内容；内部格式未定义 |
| `top_k` | integer | `10` | Top-K 采样参数 |
| `top_p` | number | `1` | Top-P 采样参数 |
| `temperature` | number | `1` | 采样温度 |
| `text_split_method` | string | `"按标点符号切"` | 文本切分方式 |
| `batch_size` | integer | `1` | 推理批大小 |
| `batch_threshold` | number | `0.75` | 批处理阈值 |
| `split_bucket` | boolean | `true` | 是否启用分桶 |
| `fragment_interval` | number | `0.3` | 音频片段间隔 |
| `media_type` | string | `"wav"` | 输出媒体格式 |
| `parallel_infer` | boolean | `true` | 是否并行推理 |
| `repetition_penalty` | number | `1.35` | 重复惩罚系数 |
| `seed` | integer | `-1` | 随机种子 |
| `sample_steps` | integer | `16` | 采样步数 |
| `if_sr` | boolean | `false` | 是否启用超分辨率等后处理；具体语义以实现为准 |

### 6.5 `inferWithClassic`

| 字段 | 类型 | 默认值 | 说明 |
|---|---:|---|---|
| `app_key` | string | `""` | 应用标识或密钥，具体用途由服务端决定 |
| `dl_url` | string | `""` | 下载地址，具体用途由服务端决定 |
| `version` | string | `"v4"` | 模型版本 |
| `gpt_model_name` | string | `""` | GPT 模型名称 |
| `sovits_model_name` | string | `""` | SoVITS 模型名称 |
| `ref_audio_path` | string | `""` | 参考音频路径 |
| `prompt_text` | string | `""` | 参考音频对应的提示文本 |
| `prompt_text_lang` | string | `""` | 提示文本语言 |
| `text` | string | `""` | 待合成文本 |
| `text_lang` | string | `""` | 待合成文本语言 |
| `top_k` | integer | `10` | Top-K 采样参数 |
| `top_p` | number | `1` | Top-P 采样参数 |
| `temperature` | number | `1` | 采样温度 |
| `text_split_method` | string | `"按标点符号切"` | 文本切分方式 |
| `batch_size` | integer | `1` | 推理批大小 |
| `batch_threshold` | number | `0.75` | 批处理阈值 |
| `split_bucket` | boolean | `true` | 是否启用分桶 |
| `speed_facter` | number | `1` | 语速因子；字段名按原始 API 保留 |
| `fragment_interval` | number | `0.3` | 音频片段间隔 |
| `media_type` | string | `"wav"` | 输出媒体格式 |
| `parallel_infer` | boolean | `true` | 是否并行推理 |
| `repetition_penalty` | number | `1.35` | 重复惩罚系数 |
| `seed` | integer | `-1` | 随机种子 |
| `sample_steps` | integer | `16` | 采样步数 |
| `if_sr` | boolean | `false` | 是否启用超分辨率等后处理；具体语义以实现为准 |

### 6.6 `openaiLikeInfer`

| 字段 | 类型 | 默认值 | 说明 |
|---|---:|---|---|
| `model` | string | `""` | 模型名称 |
| `input` | string | `""` | 待合成文本 |
| `voice` | string | `""` | 音色/说话人名称 |
| `response_format` | string | `"mp3"` | 输出格式 |
| `speed` | number | `1` | 语速 |
| `other_params` | object | 见下表 | 扩展推理参数 |

`other_params` 字段：

| 字段 | 类型 | 默认值 | 说明 |
|---|---:|---|---|
| `app_key` | string | `""` | 应用标识或密钥 |
| `text_lang` | string | `"中英混合"` | 输入文本语言 |
| `prompt_lang` | string | `"中文"` | 提示文本语言 |
| `emotion` | string | `"默认"` | 情感标签 |
| `top_k` | integer | `10` | Top-K 采样参数 |
| `top_p` | number | `1` | Top-P 采样参数 |
| `temperature` | number | `1` | 采样温度 |
| `text_split_method` | string | `"按标点符号切"` | 文本切分方式 |
| `batch_size` | integer | `1` | 推理批大小 |
| `batch_threshold` | number | `0.75` | 批处理阈值 |
| `split_bucket` | boolean | `true` | 是否启用分桶 |
| `fragment_interval` | number | `0.3` | 音频片段间隔 |
| `parallel_infer` | boolean | `true` | 是否并行推理 |
| `repetition_penalty` | number | `1.35` | 重复惩罚系数 |
| `sample_steps` | integer | `16` | 采样步数 |
| `if_sr` | boolean | `false` | 是否启用超分辨率等后处理；具体语义以实现为准 |
| `seed` | integer | `-1` | 随机种子 |

## 7. 文件与服务管理

### 7.1 上传文件

`POST /upload`

请求格式：`multipart/form-data`

| 字段 | 类型 | 必填 | 说明 |
|---|---|:---:|---|
| `file` | binary | 是 | 待上传文件 |

```bash
curl -X POST "$BASE_URL/upload" \
  -F "file=@/path/to/audio.wav"
```

上传成功后的文件标识、路径或 URL 未在 OpenAPI 中定义。

### 7.2 下载输出文件

`GET /outputs/{result_path}`

| 参数 | 位置 | 类型 | 必填 | 说明 |
|---|---|---:|:---:|---|
| `result_path` | path | string | 是 | 输出文件路径或标识；具体格式未定义 |

```bash
curl "$BASE_URL/outputs/example.wav" --output example.wav
```

若 `result_path` 含 `/`、空格或其他特殊字符，需要按服务端的路由规则进行 URL 编码。

### 7.3 关闭服务

`POST /shutdown`

| 字段 | 类型 | 必填 | 说明 |
|---|---|:---:|---|
| `password` | string | 是 | 关机密码 |

```bash
curl -X POST "$BASE_URL/shutdown" \
  -H "Content-Type: application/json" \
  -d '{"password":"YOUR_SHUTDOWN_PASSWORD"}'
```

> 该操作会停止服务。不要在公开客户端中保存关机密码，也不要将此接口直接暴露到公网。

## 8. 错误响应

### 8.1 `422 Validation Error`

当路径参数或请求体不符合数据模型时，FastAPI 可能返回：

```json
{
  "detail": [
    {
      "loc": ["body", "password"],
      "msg": "Field required",
      "type": "missing",
      "input": null,
      "ctx": {}
    }
  ]
}
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `detail` | array | 校验错误列表 |
| `detail[].loc` | array<string\|integer> | 错误字段的位置 |
| `detail[].msg` | string | 错误说明 |
| `detail[].type` | string | 错误类型 |
| `detail[].input` | any | 导致错误的输入；可能不存在 |
| `detail[].ctx` | object | 补充上下文；可能不存在 |

## 9. 当前 OpenAPI 定义中的待补充项

为了让文档和客户端生成结果更可靠，建议后续在 FastAPI 服务端补充：

1. `servers`：正式、测试和本地服务地址。
2. 各接口的 `description`：说明业务语义、前置条件和典型场景。
3. 成功响应模型：明确字段、状态码、媒体类型及文件流行为。
4. 参数约束：为语言、情感、媒体格式等补充枚举、范围和示例。
5. 业务必填项：避免关键字段以空字符串作为默认值。
6. 统一错误模型：补充 `400`、`401/403`、`404`、`409`、`500` 等业务错误。
7. 鉴权与安全：明确 `app_key` 的传递方式，并限制 `/shutdown`、模型安装和删除接口的访问权限。
8. 命名兼容：确认 `speed_facter` 是否为既有客户端依赖的字段；若是拼写错误，可在兼容期同时支持 `speed_factor`。
