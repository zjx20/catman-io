"""远程识别。帧线程只投递已确认的增量，VAD 收口后 worker 才能取到转写。"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import math
import time
from typing import TYPE_CHECKING

import numpy as np

from catman_io.audio.frames import SAMPLE_RATE
from catman_io.config import RemoteAsrConfig
from catman_io.voice import RemoteError, RemoteUnavailable, VoiceDiscovery, io_timeout, safe_error

from . import Transcript
from .protocol import LANGUAGES, MAX_PREVIEWS, MAX_SAMPLES, MIN_SAMPLES, MODEL
from .remote_transport import Connection, RemoteTransport

if TYPE_CHECKING:
    from catman_io.vad.endpoint import Endpointer


log = logging.getLogger(__name__)


def _audio(audio: np.ndarray | None) -> memoryview:
    if audio is None or audio.ndim != 1 or not MIN_SAMPLES <= len(audio) <= MAX_SAMPLES:
        raise RemoteError("expected mono PCM between 80 ms and 65 seconds")
    return memoryview(np.ascontiguousarray(audio, dtype="<i2")).cast("B")


def _parse(data: bytes | str, model: str, samples: int, transport: RemoteTransport) -> Transcript:
    try:
        result = json.loads(data)
    except (ValueError, RecursionError):
        raise RemoteError("invalid ASR response") from None
    if not isinstance(result, dict):
        raise RemoteError("invalid ASR response")
    if "error" in result:
        if result["error"] in ("busy", "timeout", "inference_failed"):
            raise RemoteUnavailable("ASR service unavailable")
        raise RemoteError("ASR server rejected the request")
    ms = result.get("inference_ms")
    if (
        result.get("op") != "result"
        or type(result.get("samples")) is not int
        or result["samples"] != samples
        or not isinstance(result.get("text"), str)
        or not isinstance(result.get("language"), str)
        or result["language"] not in LANGUAGES
        or type(ms) not in (int, float)
        or not math.isfinite(ms)
        or ms < 0
    ):
        raise RemoteError("invalid ASR response")
    text = result["text"]
    transport.auth.check_public(text, "ASR")
    return Transcript(
        text,
        raw=text,
        language=result["language"],
        elapsed=ms / 1000,
        duration=samples / SAMPLE_RATE,
        model=transport.auth.model(result.get("model"), model),
    )


class RemoteRecognizer:
    """对话启动时调用 start，退出时 close。帧线程只投递单句任务，独立的 transcribe 走 HTTP。"""

    def __init__(self, cfg: RemoteAsrConfig, *, directory: VoiceDiscovery | None = None):
        self.cfg = cfg
        self.transport = RemoteTransport(cfg, directory)
        self.retry_http = True  # 直接切换 Live 时禁用隐式 HTTP 补发
        self.current: RemoteStream | None = None
        self._closed = False

    def start(self) -> None:
        """异步预连接，不等待发现、DNS、握手或重试。"""
        self.transport.start()

    def close(self) -> None:
        self._closed = True
        self.cancel()
        self.transport.close()

    def __enter__(self) -> RemoteRecognizer:
        self.start()
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def feed(self, ep: Endpointer) -> None:
        if self.current and (self.current.generation != ep.generation or self.current.sealed):
            self.cancel()
        pcm = ep.take_audio()
        if pcm is not None:
            if self.current is None:
                self.current = RemoteStream(self, ep.generation)
            self.current.push(pcm)
        if self.current and ep.ready_for_preview(self.cfg.early_ms):
            self.current.preview()

    def seal(self, audio: np.ndarray, *, detach: bool = False) -> RemoteStream:
        """正常回合可由 cancel 打断。listen 将已保存的句子交给结果队列，继续采集下一句。"""
        if self.current is None or self.current.sealed:
            self.current = RemoteStream(self)
        stream = self.current
        stream.seal(audio)
        if detach:
            self.current = None
        return stream

    def cancel(self) -> None:
        if self.current:
            self.current.cancel()
            self.current = None

    def transcribe(self, audio: np.ndarray) -> Transcript:
        """诊断命令按整句 POST。已有长连接时取它的直连地址，单独调用时按需发现。"""
        if self._closed:
            raise RemoteError("ASR recognizer closed")
        pcm = _audio(audio)

        async def post() -> Transcript:
            try:
                data, model, _ = await self.transport.post(pcm)
                return _parse(data, model, len(pcm) // 2, self.transport)
            except Exception as exc:
                url = self.transport.fallback(safe_error(exc), retry_http=True, streaming=False)
                if not url:
                    raise
            data, model, _ = await self.transport.post(pcm, url)
            return _parse(data, model, len(pcm) // 2, self.transport)

        try:
            if self.transport.loop is None:
                return asyncio.run(asyncio.wait_for(post(), self.cfg.timeout))
            task = asyncio.run_coroutine_threadsafe(post(), self.transport.loop)
            try:
                return task.result(timeout=self.cfg.timeout)
            except concurrent.futures.TimeoutError:
                task.cancel()
                raise RemoteUnavailable("ASR timeout") from None
        except Exception as exc:
            raise safe_error(exc) from None


class RemoteStream:
    """一条发言的音频、试算及结果。多句共用连接，串行区一直覆盖到 ready。"""

    def __init__(self, owner: RemoteRecognizer, generation: int | None = None):
        self.owner = owner
        self.generation = generation
        self.previews = 0
        self.model = "" if owner.transport.directory else MODEL
        self.reused = self.ready = self.fallback = False
        self.received_at: float | None = None
        self._samples = self._requested = 0
        self._final: np.ndarray | None = None
        self._deadline = 0.0
        self._result: concurrent.futures.Future[Transcript] = concurrent.futures.Future()
        # bytes 追加音频，int 试算指定长度，None 收口。单句输入总量有硬上限。
        self._queue: asyncio.Queue[bytes | int | None] = asyncio.Queue()
        self._loop = owner.transport.start()
        self._task: concurrent.futures.Future | None = asyncio.run_coroutine_threadsafe(
            self._run(), self._loop
        )
        self._task.add_done_callback(self._finished)

    @property
    def sealed(self) -> bool:
        return self._final is not None

    def _finished(self, task: concurrent.futures.Future) -> None:
        self._task = None  # 解除完成回调对整段音频的循环引用
        if self._result.done():
            return
        if task.cancelled():
            self._result.cancel()
        elif (error := task.exception()) and self._result.set_running_or_notify_cancel():
            self._result.set_exception(safe_error(error))

    def _put(self, item: bytes | int | None) -> None:
        if not self._result.done():
            self._loop.call_soon_threadsafe(self._queue.put_nowait, item)

    def push(self, pcm: np.ndarray) -> None:
        self._samples += len(pcm)
        if self._samples <= MAX_SAMPLES:
            self._put(pcm.astype("<i2", copy=False).tobytes())

    def preview(self) -> None:
        if self._requested != self._samples and self.previews < MAX_PREVIEWS and self._samples <= MAX_SAMPLES:
            self._requested = self._samples
            self._put(self._samples)

    def seal(self, audio: np.ndarray) -> None:
        self._deadline = time.monotonic() + self.owner.cfg.timeout
        self._final = audio
        self._put(None)

    def cancel(self) -> None:
        task = self._task
        if self._result.cancel() and task:
            task.cancel()

    def done(self) -> bool:
        return self._result.done() or (self.sealed and time.monotonic() >= self._deadline)

    def result(self) -> Transcript:
        try:
            return self._result.result(timeout=max(0.0, self._deadline - time.monotonic()))
        except concurrent.futures.TimeoutError:
            self.cancel()
            raise RemoteUnavailable("ASR timeout") from None
        except concurrent.futures.CancelledError:
            raise RemoteError("ASR cancelled") from None

    def stats(self, transcript: Transcript | None = None) -> dict:
        return {
            "model": transcript.model if transcript else self.model,
            "previews": self.previews,
            "reused": self.reused,
            "ready_at_endpoint": self.reused and self.ready,
            "fallback": self.fallback,
            "inference_ms": round(transcript.elapsed * 1000, 1) if transcript else None,
        }

    async def _run(self) -> None:
        transport = self.owner.transport
        async with transport.serial:
            link = None
            try:
                link = await transport.connection()
                self.model = link.endpoint.model
                tr = await self._stream(link)
            except asyncio.CancelledError:
                if link is not None:
                    transport.discard(link)
                raise
            except Exception as exc:
                error = safe_error(exc)
                if link is not None:
                    transport.discard(link, error)
                url = transport.fallback(error, retry_http=self.owner.retry_http, streaming=True)
                if not url:
                    raise error from None
                self.fallback = True
                if not self.sealed:
                    while await self._queue.get() is not None:
                        pass
                pcm = _audio(self._final)
                # 直连和补发共享收口后的等待时间。不能等 worker 发现超时才停止上传。
                remaining = self._deadline - time.monotonic()
                if remaining <= 0 or self._result.cancelled():
                    raise RemoteUnavailable("ASR timeout") from None
                async with io_timeout(remaining):
                    data, model, self.received_at = await transport.post(pcm, url)
                    tr = _parse(data, model, len(pcm) // 2, transport)
                if self._result.set_running_or_notify_cancel():
                    self._result.set_result(tr)
                return

            # 结果已确定，先交给应答器。重置的往返耗时不计入本轮，下一句仍需等到 ready。
            if not self._result.set_running_or_notify_cancel():
                transport.discard(link)
                return
            self._result.set_result(tr)
            try:
                reply = await link.request({"op": "reset"})
                if json.loads(reply) != {"op": "ready"}:
                    raise RemoteError("invalid ASR reset response")
            except Exception as exc:
                log.warning("ASR reset failed: %s", safe_error(exc))
                transport.discard(link, safe_error(exc))

    async def _stream(self, link: Connection) -> Transcript:
        sent = bytearray()
        candidate = None
        while True:
            item = await self._queue.get()
            if isinstance(item, bytes):
                candidate = None  # 换气后又开口，作废之前的结果，保留句中的停顿
                sent.extend(item)
                await link.send(item)
                continue
            if item is None:
                pcm = _audio(self._final)
                if sent != pcm[: len(sent)]:
                    raise RemoteError("ASR audio prefix mismatch")
                if candidate is not None and len(sent) == len(pcm):
                    self.reused = True
                    return candidate
                await link.send(pcm[len(sent) :])  # 强制截断时补齐最后一帧
                samples = len(pcm) // 2
            else:
                if item != self._samples or self.previews >= MAX_PREVIEWS:
                    continue  # 建连或前一次推理期间又开口，略过已经过期的试算
                self.previews += 1
                samples = item
            data = await link.request({"op": "recognize", "samples": samples})
            # 只在采用结果后读取。作废的预览由下一个 recognize 覆盖，reset 不参与计时。
            self.received_at = link.received_at
            candidate = _parse(data, self.model, samples, self.owner.transport)
            if item is None:
                return candidate
            self.ready = self._final is None
