"""真实模型的测试：没有下载模型时自动跳过。

用 GSVI 合成一句"阿米娅，现在几点了"作为音频（GSVI 没在跑也跳过），喂给唤醒、VAD、识别三个组件，
验证：唤醒词能被检出、VAD 能分出人声和静音、识别结果里含"几点"。这是不用麦克风的端到端验证。
"""

import asyncio
import wave
from pathlib import Path

import httpx
import numpy as np
import pytest

from amiya.audio.asr import SpeechRecognizer
from amiya.audio.tts import GsviTtsClient
from amiya.audio.vad import VoiceActivityDetector
from amiya.audio.wake_word import WakeWordDetector
from amiya.config import PROJECT_ROOT, AudioSettings, TTSSettings, load_settings

audio = AudioSettings()
MODELS = PROJECT_ROOT / audio.models_dir
HAS_MODELS = (MODELS / audio.kws.dir).is_dir() and (MODELS / audio.vad.model).is_file() and (MODELS / audio.asr.dir).is_dir()
pytestmark = pytest.mark.skipif(not HAS_MODELS, reason="没有下载语音模型（scripts/download_voice_models.py）")


def _gsvi_up(base_url: str) -> bool:
    try:
        return httpx.get(f"{base_url}/version", timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


@pytest.fixture(scope="module")
def utterance() -> np.ndarray:
    """用 GSVI 合成"阿米娅，现在几点了"，重采样到 16 kHz 单声道 int16，前后各垫 0.5 秒静音。"""
    settings = load_settings()
    if not _gsvi_up(settings.tts.base_url):
        pytest.skip("GSVI 没在运行")

    async def synth():
        tts = GsviTtsClient(settings.tts, PROJECT_ROOT / "data" / "audio")
        try:
            return await tts.synthesize("阿米娅，现在几点了？")
        finally:
            await tts.close()

    return _load_16k(asyncio.run(synth()))


def _load_16k(path: Path) -> np.ndarray:
    """读 GSVI 的 48 kHz wav，降到 16 kHz，前后各垫 0.5 秒静音。

    直接每 3 个点取 1 个会产生混叠，唤醒模型就认不出了（实测），所以先低通再抽点：
    有 scipy 用它，没有就用 3 点平均做个粗糙的低通。
    """
    with wave.open(str(path), "rb") as w:
        rate, channels = w.getframerate(), w.getnchannels()
        samples = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).reshape(-1, channels)[:, 0]
    step = rate // audio.sample_rate
    try:
        from scipy.signal import resample_poly
        samples = resample_poly(samples.astype(np.float32), 1, step).astype(np.int16)
    except ImportError:
        smoothed = np.convolve(samples.astype(np.float32), np.ones(step) / step, mode="same")
        samples = smoothed[::step].astype(np.int16)
    pad = np.zeros(audio.sample_rate // 2, dtype=np.int16)
    return np.concatenate([pad, samples, pad])


def _frames(samples: np.ndarray):
    n = audio.frame_samples
    for start in range(0, len(samples) - n + 1, n):
        yield samples[start:start + n]


def test_wake_word_detected_in_synthesized_utterance(utterance):
    # 唤醒模型对合成语音的检出率实测约 7/8（每次合成都不一样），所以给三次机会：合成三遍，检出一遍即可
    detector = WakeWordDetector(audio, MODELS)
    hits = [i for i, frame in enumerate(_frames(utterance)) if detector.detect(frame)]
    if not hits:
        settings = load_settings()

        async def synth_again():
            tts = GsviTtsClient(settings.tts, PROJECT_ROOT / "data" / "audio")
            try:
                return [await tts.synthesize("阿米娅，现在几点了？") for _ in range(2)]
            finally:
                await tts.close()

        for path in asyncio.run(synth_again()):
            detector.reset()
            samples = _load_16k(path)
            hits = [i for i, frame in enumerate(_frames(samples)) if detector.detect(frame)]
            if hits:
                break
    assert hits, "三次合成都没有检出唤醒词"
    assert hits[0] * audio.frame_ms < 2500, "唤醒词应该在前两秒内被检出"


def test_vad_separates_speech_from_padding(utterance):
    vad = VoiceActivityDetector(audio, MODELS)
    flags = [vad.is_speech(frame) for frame in _frames(utterance)]
    lead = audio.sample_rate // 2 // audio.frame_samples          # 开头垫的静音帧数
    assert not any(flags[: lead // 2]), "开头的静音不该被判为人声"
    assert sum(flags) > len(flags) * 0.2, "中间的人声应该被检出"


def test_asr_transcribes_synthesized_utterance(utterance):
    text = SpeechRecognizer(audio, MODELS).transcribe(utterance)
    assert "几点" in text, f"识别结果：{text}"
