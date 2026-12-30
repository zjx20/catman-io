"""Catman 与独立 SenseVoice 服务共用的 v1 协议常量。"""

from __future__ import annotations

import os
from pathlib import Path

from catman_io.audio.frames import FRAME_SAMPLES, SAMPLE_RATE

MODEL = "sense-voice-2024-07"
TOKEN_ENV = "CATMAN_IO_ASR_TOKEN"
MIN_SAMPLES = FRAME_SAMPLES
MAX_SAMPLES = SAMPLE_RATE * 65  # 默认 60 秒发言，另留起声前预留及尾音
CHUNK_BYTES = 64 * 1024
HEARTBEAT_SECONDS = 25.0  # 空闲时发 WebSocket Ping，不占用识别次数
MAX_PREVIEWS = 2  # 长句多次换气也要给最终识别留一次机会
LANGUAGES = {"yue", "zh", "en", "ja", "ko", "unknown"}


def read_token(name: str = TOKEN_ENV) -> str:
    """只读指定环境变量或对应的 *_FILE，错误中不包含密钥和路径。"""
    value = os.environ.get(name, "")
    file = os.environ.get(name + "_FILE")
    if not value and file:
        try:
            value = Path(file).read_text(encoding="ascii").strip()
        except (OSError, ValueError):
            raise ValueError(f"cannot read {name}_FILE") from None
    if not 16 <= len(value) <= 256 or not all("!" <= c <= "~" for c in value):
        raise ValueError(f"set {name} or {name}_FILE to a 16-256 character ASCII token without spaces")
    return value
