"""Catman 与独立 SenseVoice 服务共用的 v1 协议常量。"""

from __future__ import annotations

from catman_io.audio.frames import FRAME_SAMPLES, SAMPLE_RATE
from catman_io.voice_protocol import CHUNK_BYTES as CHUNK_BYTES
from catman_io.voice_protocol import HEARTBEAT_SECONDS as HEARTBEAT_SECONDS
from catman_io.voice_protocol import read_token as _read_token

MODEL = "sense-voice-2024-07"
TOKEN_ENV = "CATMAN_IO_ASR_TOKEN"
MIN_SAMPLES = FRAME_SAMPLES
MAX_SAMPLES = SAMPLE_RATE * 65  # 默认 60 秒发言，另留起声前预留及尾音
MAX_PREVIEWS = 2  # 长句多次换气也要给最终识别留一次机会
LANGUAGES = {"yue", "zh", "en", "ja", "ko", "unknown"}


def read_token(name: str = TOKEN_ENV) -> str:
    return _read_token(name)
