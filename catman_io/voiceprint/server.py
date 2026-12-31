"""与 SenseVoice 同进程，独立连接上限、推理线程和忙碌状态。没有成员库。"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from aiohttp import WSMsgType, web

from .protocol import ID_BYTES, MAX_SAMPLES, MIN_SAMPLES, MODEL, encode

log = logging.getLogger(__name__)
MODEL_SHA256 = "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b"
Extractor = Callable[[np.ndarray], np.ndarray | None]


class CampPlus:
    def __init__(self, path: Path):
        import sherpa_onnx as so

        if hashlib.sha256(path.read_bytes()).hexdigest() != MODEL_SHA256:
            raise ValueError("speaker model checksum mismatch")
        cfg = so.SpeakerEmbeddingExtractorConfig(model=str(path), num_threads=1, debug=False, provider="cpu")
        if not cfg.validate():
            raise ValueError("invalid speaker extractor configuration")
        self.model = so.SpeakerEmbeddingExtractor(cfg)

    def __call__(self, audio: np.ndarray) -> np.ndarray | None:
        stream = self.model.create_stream()
        stream.accept_waveform(16000, audio.astype(np.float32) / 32768.0)
        stream.input_finished()
        if not self.model.is_ready(stream):
            return None
        return np.asarray(self.model.compute(stream), dtype=np.float32)


class SpeakerService:
    def __init__(self, extract: Extractor):
        self.extract = extract
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="voice-speaker")
        self.running: asyncio.Future | None = None

    async def cleanup(self, app: web.Application) -> None:
        self.pool.shutdown(wait=True, cancel_futures=True)

    async def exchange(self, ws: web.WebSocketResponse) -> None:
        async for msg in ws:
            if msg.type != WSMsgType.BINARY:
                await ws.send_json({"error": "invalid_request"})
                return
            size = len(msg.data) - ID_BYTES
            if size % 2 or not MIN_SAMPLES * 2 <= size <= MAX_SAMPLES * 2:
                await ws.send_json({"error": "invalid_pcm"})
                return
            await ws.send_json(await self._request(msg.data))
            del msg  # 不在空闲长连接上保留上一段唤醒录音

    async def _request(self, packet: bytes) -> dict:
        audio = np.frombuffer(packet, dtype="<i2", offset=ID_BYTES)
        result = {"id": packet[:ID_BYTES].hex(), "model": MODEL, "samples": len(audio)}
        if self.running is not None and not self.running.done():
            return {**result, "error": "busy"}
        if not audio.any():
            return {**result, "error": "no_voice"}
        # 从判断到提交之间没有 await。断线取消协程也不能提前释放推理名额。
        task = self.running = asyncio.get_running_loop().run_in_executor(self.pool, self.extract, audio)
        task.add_done_callback(self._release)
        try:
            vector = await asyncio.shield(task)
            if vector is None:
                return {**result, "error": "no_voice"}
            return {**result, "op": "result", "embedding": encode(vector)}
        except Exception as exc:
            log.warning("speaker extraction failed (%s)", type(exc).__name__)
            return {**result, "error": "inference_failed"}

    def _release(self, task: asyncio.Future) -> None:
        if self.running is task:
            self.running = None
        if not task.cancelled():
            task.exception()  # 请求端已离开时也收掉异常，不把底层参数交给事件循环日志
