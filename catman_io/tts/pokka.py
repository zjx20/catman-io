"""VPS 专用 Pokka CPU 后端。只在启动独立推理服务时导入原生引擎。"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import numpy as np

from catman_io.audio.frames import SAMPLE_RATE, to_int16

from .pokka_model import LANGUAGE, VOICE, verify_model

NATIVE_RATE = 24000


def resample_stream(chunks: Iterator[np.ndarray]) -> Iterator[bytes]:
    """每句独享一个滤波器。正常收尾要取出延迟样本，打断时直接丢弃。"""
    import soxr

    converter = soxr.ResampleStream(NATIVE_RATE, SAMPLE_RATE, 1, dtype="float32", quality="HQ")
    for chunk in chunks:
        pcm = np.asarray(chunk, dtype=np.float32)
        if pcm.ndim != 1 or not np.isfinite(pcm).all():
            raise ValueError("invalid model PCM")
        if pcm.size:
            audio = converter.resample_chunk(pcm)
            if audio.size:
                yield to_int16(audio).astype("<i2", copy=False).tobytes()
    tail = converter.resample_chunk(np.empty(0, dtype=np.float32), last=True)
    if tail.size:
        yield to_int16(tail).astype("<i2", copy=False).tobytes()


class Pokka:
    def __init__(self, root: Path, *, threads: int):
        verify_model(root)
        # 在导入原生模块前确定全局线程池大小。模型、词典和音色均随镜像分发。
        os.environ["RAYON_NUM_THREADS"] = str(threads)
        os.environ["HF_HUB_OFFLINE"] = "1"
        from pokka import PokkaTTS

        self.engine = PokkaTTS.from_pretrained(root, backend="cpu")
        if self.engine.SAMPLE_RATE != NATIVE_RATE or self.engine.backend != "cpu":
            raise ValueError("unexpected Pokka backend or sample rate")

    def stream(self, text: str) -> Iterator[bytes]:
        # 固定音色和采样参数。voice 不能直接用外部输入，原生接口也接受本地文件路径。
        with closing(self.engine.stream(text, lang=LANGUAGE, voice=VOICE, temp=0.25, seed=470)) as chunks:
            yield from resample_stream(chunks)

    def warmup(self) -> None:
        audible = False
        for packet in self.stream("早晨呀！"):
            audible |= any(packet)
        if not audible:
            raise RuntimeError("Pokka warmup returned no audible PCM")
