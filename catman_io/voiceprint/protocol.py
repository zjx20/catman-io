"""一次请求一条二进制消息：16 字节随机编号 + 16 kHz 单声道 PCM16LE。"""

from __future__ import annotations

import base64

import numpy as np

MODEL = "campplus-zh-en-advanced-v1"
DIM = 192
ID_BYTES = 16
MIN_SAMPLES = 3200
MAX_SAMPLES = 32000


def normalize(vector: np.ndarray) -> np.ndarray:
    values = np.asarray(vector, dtype=np.float32)
    if values.shape != (DIM,) or not np.isfinite(values).all():
        raise ValueError("invalid speaker embedding")
    norm = float(np.linalg.norm(values.astype(np.float64)))
    if not 1e-8 < norm < 1e8:
        raise ValueError("invalid speaker embedding norm")
    return values / norm


def encode(vector: np.ndarray) -> str:
    return base64.b64encode(normalize(vector).astype("<f4").tobytes()).decode("ascii")


def decode(encoded: object) -> np.ndarray:
    if not isinstance(encoded, str) or len(encoded) != DIM * 4 * 4 // 3:
        raise ValueError("invalid speaker embedding length")
    values = np.frombuffer(base64.b64decode(encoded, validate=True), dtype="<f4")
    if not 0.999 <= np.linalg.norm(values.astype(np.float64)) <= 1.001:
        raise ValueError("expected unit speaker embedding")
    return normalize(values)
