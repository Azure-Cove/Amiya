"""配置加载与校验。

configs/ 目录下的所有配置文件、提示词，以及 .env 里的密钥，
都在这里一次性读进内存，组装成一个 Settings 对象供其他模块使用。
其他模块一律不自己读配置文件，只接收 Settings 或它的某个子项。

用 pydantic 定义每个配置块的结构：字段名、类型、默认值一目了然，
配置写错时会给出明确的报错位置。
"""

import json
import os
from pathlib import Path

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel

# src/amiya/config.py 往上两层就是项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


# ---------- 各配置块的结构 ----------

class AppSettings(BaseModel):
    mode: str = "cli"
    speak_replies: bool = True
    data_dir: str = "data"
    log_dir: str = "logs"
    log_level: str = "INFO"


class ToolsSettings(BaseModel):
    """工具调用的沙箱与限制。"""
    workspace_dir: str = "data/workspace"
    trash_dir: str = "data/trash"
    timeout_seconds: float = 30
    max_result_chars: int = 4000
    max_rounds: int = 5
    auto_allow: list[str] = []
    deny: list[str] = []


class ApiSettings(BaseModel):
    """Amiya 自身的 HTTP / WebSocket 服务（api/）。令牌在 .env 的 AMIYA_API_TOKEN 里。"""
    enabled: bool = True
    host: str = "0.0.0.0"
    port: int = 8800
    confirm_timeout_seconds: float = 30


class GsviSettings(BaseModel):
    """本机 GSVI 语音服务怎么启动（scripts/launch.py 用）。"""
    auto_start: bool = True
    dir: str = "GPT-SoVITS-Inference"
    python: str = "runtime/python.exe"
    bind_host: str = "127.0.0.1"
    startup_timeout_seconds: int = 180


class LLMSettings(BaseModel):
    base_url: str
    model: str
    temperature: float = 0.7
    max_tokens: int = 1024
    enable_thinking: bool | None = False
    timeout_seconds: float = 60


class EmbeddingSettings(BaseModel):
    base_url: str
    model: str
    timeout_seconds: float = 30


class TTSSettings(BaseModel):
    base_url: str
    version: str = "v4"
    model_name: str
    text_lang: str = "中文"
    prompt_text_lang: str = "中文"
    default_emotion: str = "默认"
    speed: float = 1.0
    media_type: str = "wav"
    timeout_seconds: float = 120
    parallel_infer: bool = False
    sample_steps: int = 8


class KwsSettings(BaseModel):
    dir: str = "sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01"
    threshold: float = 0.15
    score: float = 4.0
    num_threads: int = 2


class VadSettings(BaseModel):
    model: str = "silero_vad.onnx"
    threshold: float = 0.5


class AsrSettings(BaseModel):
    dir: str = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
    model: str = "model.int8.onnx"
    language: str = "zh"
    use_itn: bool = True
    num_threads: int = 2


class AudioSettings(BaseModel):
    sample_rate: int = 16000
    channels: int = 1
    frame_ms: int = 32
    input_device: int | str | None = None
    listen_mode: str = "key"          # key = 按住说话；wake = 唤醒词
    push_to_talk_key: str = "space"   # 按住哪个键说话：pynput 的键名（space / ctrl_r / f8 …）或单个字符
    ptt_pre_roll_ms: int = 200        # 按下之前多少毫秒的音频也带上，手比嘴慢一点不丢字
    wake_words: list[str] = ["阿米娅", "阿米雅", "阿米呀"]
    wake_word_variants: list[str] = ["阿米亚", "阿弥娅", "阿蜜娅", "阿米", "米娅", "米雅", "米呀", "娅", "雅", "呀", "亚"]
    wake_by_asr: bool = True
    pre_roll_ms: int = 500
    ack_after_silence_ms: int = 600
    ack_text: str = "我在。"
    ack_wait_ms: int = 6000
    silence_timeout_ms: int = 800
    max_speech_ms: int = 15000
    min_speech_ms: int = 300
    min_peak: int = 500
    confirm_words: list[str] = ["好", "可以", "确认", "是", "行", "对", "执行", "同意"]
    deny_words: list[str] = ["不", "别", "取消", "算了", "停"]
    confirm_timeout_ms: int = 8000
    tts_chunk_min_chars: int = 6
    models_dir: str = "data/models"
    kws: KwsSettings = KwsSettings()
    vad: VadSettings = VadSettings()
    asr: AsrSettings = AsrSettings()

    @property
    def frame_samples(self) -> int:
        """一帧包含的采样点数，例如 16000 Hz * 32 ms = 512。"""
        return self.sample_rate * self.frame_ms // 1000


class ShortTermMemorySettings(BaseModel):
    max_turns: int = 20
    max_tool_result_chars: int = 500


class LongTermMemorySettings(BaseModel):
    enabled: bool = True
    min_importance: float = 0.5
    min_user_chars: int = 4
    duplicate_threshold: float = 0.95
    update_threshold: float = 0.70
    retrieval_top_k: int = 5
    retrieval_min_score: float = 0.5
    keyword_min_score: float = 0.3
    profile_top_k: int = 3
    weight_similarity: float = 0.7
    weight_importance: float = 0.2
    weight_recency: float = 0.1
    weight_keyword: float = 0.3
    summarize_every_turns: int = 10   # 本次对话轮数达到这个数，退出时做一次归纳压缩
    expire_days: int = 30             # 计划、事件所指的时间过去这么多天以上就算过期
    max_merge_pairs: int = 20         # 一次归纳最多让模型判断多少对相似记忆
    session_keep: int = 5             # 保留最近几条会话摘要


class DocumentSettings(BaseModel):
    """文档资料库（RAG）。"""
    enabled: bool = True
    db_path: str = "data/memory/documents.sqlite3"
    folder: str = "data/documents"
    extensions: list[str] = [".txt", ".md"]
    chunk_chars: int = 250
    embed_batch_size: int = 16
    retrieval_top_k: int = 6
    retrieval_min_score: float = 0.5
    keyword_min_score: float = 0.3
    keyword_weight: float = 0.5
    max_context_chars: int = 1500


class MemorySettings(BaseModel):
    db_path: str
    short_term: ShortTermMemorySettings
    long_term: LongTermMemorySettings
    documents: DocumentSettings = DocumentSettings()


class QuietHours(BaseModel):
    start: str = "23:00"
    end: str = "08:00"


class GreetingSlot(BaseModel):
    name: str
    time: str            # "HH:MM"
    hint: str = ""       # 给模型的一句提示，说明这个时刻该说什么


class ProactiveSettings(BaseModel):
    enabled: bool = True
    check_interval_seconds: int = 30
    greetings: list[GreetingSlot] = []
    greeting_window_minutes: int = 60
    quiet_hours: QuietHours = QuietHours()
    cooldown_minutes: int = 30
    max_per_day: int = 8
    state_file: str = "data/state/proactive.json"
    reminders_file: str = "data/state/reminders.json"


class VTubeSettings(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8001
    token_file: str = "data/state/vtube_token.json"
    fps: int = 20
    mouth_gain: float = 1.5
    idle_sway: bool = True
    transition_seconds: float = 0.35        # 换表情时参数逼近目标的时间常数：约 3 倍这个时间基本到位
    mouth_smoothing_seconds: float = 0.04   # 嘴巴的时间常数，要短，不然口型跟不上音节


class AvatarSettings(BaseModel):
    """虚拟形象（avatar/）：情绪名 -> VTube Studio 输入参数的值。"""
    enabled: bool = True
    vtube: VTubeSettings = VTubeSettings()
    default_emotion: str = "平静"
    emotions: dict[str, dict[str, float]] = {}


class Prompts(BaseModel):
    """configs/prompts/*.md 的内容，原样读入。"""
    system: str
    persona: str
    memory: str
    proactive: str


class Settings(BaseModel):
    """整个项目的配置总入口。"""
    project_root: Path
    app: AppSettings
    tools: ToolsSettings
    api: ApiSettings
    gsvi: GsviSettings
    llm: LLMSettings
    embedding: EmbeddingSettings
    tts: TTSSettings
    audio: AudioSettings
    memory: MemorySettings
    proactive: ProactiveSettings
    avatar: AvatarSettings
    prompts: Prompts
    mcp_servers: dict
    siliconflow_api_key: str
    api_token: str = ""          # 空表示没设，API 服务不会启动


# ---------- 加载 ----------

def load_settings() -> Settings:
    """读取 configs/ 下所有文件和 .env，返回校验过的 Settings。

    任何一个文件缺失或字段类型不对，都会在这里直接抛出异常，
    这样问题在启动时就暴露，而不是等到运行中途。
    """
    # 1. 密钥：先从 .env 加载进环境变量，再读出来
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.environ.get("SILICONFLOW_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "没有找到 SILICONFLOW_API_KEY。请把 .env.example 复制为 .env 并填入密钥。"
        )

    # 2. 各 yaml 配置
    app_data = yaml.safe_load((CONFIG_DIR / "app.yaml").read_text(encoding="utf-8"))
    models_data = yaml.safe_load((CONFIG_DIR / "models.yaml").read_text(encoding="utf-8"))
    audio_data = yaml.safe_load((CONFIG_DIR / "audio.yaml").read_text(encoding="utf-8"))
    memory_data = yaml.safe_load((CONFIG_DIR / "memory.yaml").read_text(encoding="utf-8"))
    proactive_data = yaml.safe_load((CONFIG_DIR / "proactive.yaml").read_text(encoding="utf-8"))
    avatar_data = yaml.safe_load((CONFIG_DIR / "avatar.yaml").read_text(encoding="utf-8"))
    mcp_data = json.loads((CONFIG_DIR / "mcp_servers.json").read_text(encoding="utf-8"))

    # 3. 提示词
    prompts_dir = CONFIG_DIR / "prompts"
    prompts = Prompts(
        system=(prompts_dir / "system.md").read_text(encoding="utf-8"),
        persona=(prompts_dir / "amiya_persona.md").read_text(encoding="utf-8"),
        memory=(prompts_dir / "memory.md").read_text(encoding="utf-8"),
        proactive=(prompts_dir / "proactive.md").read_text(encoding="utf-8"),
    )

    # 4. 组装。pydantic 会在这里校验每个字段
    return Settings(
        project_root=PROJECT_ROOT,
        app=AppSettings(**{k: v for k, v in app_data.items() if k not in ("tools", "api", "gsvi")}),
        tools=ToolsSettings(**app_data.get("tools", {})),
        api=ApiSettings(**app_data.get("api", {})),
        gsvi=GsviSettings(**app_data.get("gsvi", {})),
        llm=LLMSettings(**models_data["llm"]),
        embedding=EmbeddingSettings(**models_data["embedding"]),
        tts=TTSSettings(**models_data["tts"]),
        audio=AudioSettings(**audio_data),
        memory=MemorySettings(**memory_data),
        proactive=ProactiveSettings(**proactive_data),
        avatar=AvatarSettings(**avatar_data),
        prompts=prompts,
        mcp_servers=mcp_data.get("servers", {}),
        siliconflow_api_key=api_key,
        api_token=os.environ.get("AMIYA_API_TOKEN", "").strip(),
    )
