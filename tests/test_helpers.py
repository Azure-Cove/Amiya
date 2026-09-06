"""三个共用小模块的测试：wav 读写、录音收尾（时长/音量/标点过滤）、向量工具。"""

import asyncio

import numpy as np

from amiya.audio.utterance import transcribe_frames
from amiya.audio.wavfile import read_wav, write_wav
from amiya.config import AudioSettings
from amiya.llm.base import ChatResponse, LLMClient, Message
from amiya.memory.vectors import embed_texts, normalize, top_matches


def test_wav_round_trip_and_downsample(tmp_path):
    samples = (np.sin(np.arange(48000) * 0.05) * 10000).astype(np.int16)   # 1 秒 48 kHz
    path = tmp_path / "a.wav"
    write_wav(path, samples, 48000)
    assert np.array_equal(read_wav(path, 48000), samples)                # 同采样率原样读回
    down = read_wav(path, 16000)
    assert len(down) == 16000 and down.dtype == np.int16                 # 降到 16 kHz
    assert abs(int(np.abs(down).max()) - 10000) < 1500                  # 幅度基本保持


class FakeASR:
    def __init__(self, text): self.text, self.calls = text, 0
    def transcribe(self, audio): self.calls += 1; return self.text


def test_transcribe_frames_guards():
    audio = AudioSettings(frame_ms=32, min_speech_ms=64, min_peak=500)
    loud = [np.full(512, 3000, dtype=np.int16)] * 4
    quiet = [np.full(512, 10, dtype=np.int16)] * 4

    asr = FakeASR("现在几点")
    assert transcribe_frames(audio, asr, loud[:1]).text == "" and asr.calls == 0          # 太短
    assert transcribe_frames(audio, asr, quiet).text == "" and asr.calls == 0             # 几乎无声
    result = transcribe_frames(audio, asr, loud)
    assert result.text == "现在几点" and result.peak == 3000 and "识别" in result.note     # 正常
    assert transcribe_frames(audio, FakeASR("。"), loud).text == ""                        # 只有标点


class FakeLLM(LLMClient):
    async def chat(self, messages, tools=None): return ChatResponse(Message(role="assistant"), {})
    async def chat_stream(self, messages, tools=None): yield ("text", "")
    async def embed(self, texts): return [[len(t), 1.0] for t in texts]
    async def close(self): pass


def test_vectors():
    assert np.allclose(normalize([3, 4]), [0.6, 0.8]) and np.array_equal(normalize([0, 0]), [0, 0])
    vectors = asyncio.run(embed_texts(FakeLLM(), ["a", "bbb", "cc"], batch_size=2))
    assert len(vectors) == 3 and all(abs(np.linalg.norm(v) - 1) < 1e-6 for v in vectors)
    matrix = np.stack(vectors)
    assert top_matches(matrix, normalize([3, 1]), top_k=2, min_similarity=0.0)[0][0] == 1   # "bbb" 最像 [3,1]
    exact = top_matches(matrix, normalize([3, 1]), top_k=5, min_similarity=0.999)
    assert len(exact) == 1 and exact[0][0] == 1 and abs(exact[0][1] - 1.0) < 1e-5
    assert top_matches(np.zeros((0, 0)), normalize([1, 0]), 3, 0.0) == []
