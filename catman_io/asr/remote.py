"""远程识别。帧线程只投递已确认的增量，VAD 收口后 worker 才能取到转写。"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import math
import threading
import time
from contextlib import suppress
from typing import TYPE_CHECKING

import numpy as np

from catman_io.audio.frames import SAMPLE_RATE
from catman_io.config import ConfigError, RemoteAsrConfig

from . import Transcript
from .protocol import CHUNK_BYTES, LANGUAGES, MAX_PREVIEWS, MAX_SAMPLES, MIN_SAMPLES, MODEL, read_token

if TYPE_CHECKING:
    import aiohttp

    from catman_io.vad.endpoint import Endpointer


class RemoteError(RuntimeError):
    """只带可公开的原因，绝不转发响应正文、URL、请求头或异常上下文。"""


class RemoteUnavailable(RemoteError):
    """网络或推理服务不可用，语音流水线可改走 Live。"""


def _http_error(status: int) -> RemoteError:
    error = RemoteUnavailable if status in (408, 429) or 500 <= status < 600 else RemoteError
    return error(f"HTTP {status}")


def _parse(data: bytes | str, samples: int) -> Transcript:
    try:
        result = json.loads(data)
    except ValueError:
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
        or result.get("model") != MODEL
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
    return Transcript(
        text, raw=text, language=result["language"], elapsed=ms / 1000, duration=samples / SAMPLE_RATE
    )


async def _reject_redirect(*args) -> None:
    raise RemoteError("ASR redirects are not allowed")


class RemoteRecognizer:
    """每条流水线一个实例。feed / seal / cancel 只由帧线程调用，单文件可直接 transcribe。"""

    def __init__(self, cfg: RemoteAsrConfig):
        try:
            import aiohttp  # noqa: F401
            from yarl import URL
        except ImportError:
            raise RuntimeError("remote ASR requires pip install 'catman-io[remote]'") from None

        try:
            url = URL(cfg.url)
            if not url.host or url.user is not None or url.password is not None or url.query or url.fragment:
                raise ValueError
            if url.scheme != "https" and not (
                url.scheme == "http" and url.host in ("127.0.0.1", "localhost", "::1")
            ):
                raise ValueError
            self.url = url
        except ValueError:
            raise ConfigError(
                "asr.remote.url requires HTTPS or loopback HTTP without credentials/query"
            ) from None
        try:
            self._token = read_token(cfg.token_env)
        except ValueError as exc:
            raise ConfigError(str(exc)) from None
        self.cfg = cfg
        self.retry_http = True  # asr / listen 可补发，启用 Live 后由语音流水线关闭
        self.current: RemoteStream | None = None

    def session(self) -> aiohttp.ClientSession:
        import aiohttp

        trace = aiohttp.TraceConfig()
        trace.on_request_redirect.append(_reject_redirect)
        return aiohttp.ClientSession(
            headers={"Authorization": f"Bearer {self._token}"},
            timeout=aiohttp.ClientTimeout(total=self.cfg.timeout),
            trace_configs=[trace],
            auto_decompress=False,
        )

    def feed(self, ep: Endpointer) -> None:
        if self.current and self.current.generation != ep.generation:
            self.cancel()
        pcm = ep.take_audio()
        if pcm is not None:
            if self.current is None:
                self.current = RemoteStream(self, ep.generation)
            self.current.push(pcm)
        if self.current and ep.ready_for_preview(self.cfg.early_ms):
            self.current.preview()

    def seal(self, audio: np.ndarray) -> RemoteStream:
        if self.current is None:
            self.current = RemoteStream(self)
        self.current.seal(audio)
        return self.current

    def cancel(self) -> None:
        if self.current:
            self.current.cancel()
            self.current = None

    def transcribe(self, audio: np.ndarray) -> Transcript:
        stream = RemoteStream(self)
        stream.seal(audio)
        return stream.result()


class RemoteStream:
    """只在有效发言期间启动一个 I/O 线程。每次停顿只算一次，等结果用 Future 阻塞，不轮询。"""

    def __init__(self, owner: RemoteRecognizer, generation: int | None = None):
        self.owner = owner
        self.generation = generation
        self.previews = 0
        self.reused = self.ready = self.fallback = False
        self._samples = self._requested = 0
        self._final: np.ndarray | None = None
        self._deadline = 0.0
        self._result: concurrent.futures.Future[Transcript] = concurrent.futures.Future()
        self._loop = asyncio.new_event_loop()
        # bytes 追加音频，int 试算指定长度，None 收口。单句输入总量有硬上限。
        self._queue: asyncio.Queue[bytes | int | None] = asyncio.Queue()
        self._task = self._loop.create_task(self._run())
        threading.Thread(target=self._work, name="remote-asr", daemon=True).start()

    def _put(self, item: bytes | int | None) -> None:
        with suppress(RuntimeError):  # 出错提前关闭的连接，在 result() 统一汇报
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
        if self._result.cancel():
            with suppress(RuntimeError):
                self._loop.call_soon_threadsafe(self._task.cancel)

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
            "model": MODEL,
            "previews": self.previews,
            "reused": self.reused,
            "ready_at_endpoint": self.reused and self.ready,
            "fallback": self.fallback,
            "inference_ms": round(transcript.elapsed * 1000, 1) if transcript else None,
        }

    def _work(self) -> None:
        import aiohttp

        try:
            self._loop.run_until_complete(self._task)
        except asyncio.CancelledError:
            self._result.cancel()
        except Exception as exc:
            with suppress(concurrent.futures.InvalidStateError):
                reason = str(exc) if isinstance(exc, RemoteError) else type(exc).__name__
                unavailable = isinstance(
                    exc, (RemoteUnavailable, asyncio.TimeoutError, OSError, aiohttp.ClientError)
                )
                error = RemoteUnavailable if unavailable else RemoteError
                self._result.set_exception(error(f"remote ASR failed: {reason}"))
        finally:
            self._loop.run_until_complete(self._loop.shutdown_asyncgens())
            self._loop.close()

    def _audio(self) -> memoryview:
        audio = self._final
        if audio is None or audio.ndim != 1 or not MIN_SAMPLES <= len(audio) <= MAX_SAMPLES:
            raise RemoteError("expected mono PCM between 80 ms and 65 seconds")
        return memoryview(np.ascontiguousarray(audio, dtype="<i2")).cast("B")

    async def _run(self) -> None:
        import aiohttp

        async with self.owner.session() as session:
            if self.generation is not None:
                try:
                    ws = await session.ws_connect(self.owner.url, max_msg_size=CHUNK_BYTES)
                    try:
                        tr = await self._stream(ws)
                        self._result.set_result(tr)  # 无需等 WebSocket 关闭握手
                        return
                    finally:
                        # 对端可能还在计算已取消的句子，不能让关闭握手长时间占住 I/O 线程。
                        with suppress(asyncio.TimeoutError, aiohttp.ClientError, ConnectionError):
                            await asyncio.wait_for(ws.close(), 1.0)
                except aiohttp.WSServerHandshakeError as exc:
                    raise _http_error(exc.status) from None
                except (aiohttp.ClientConnectionError, ConnectionError):
                    if self._result.done():
                        return
                    if not self.owner.retry_http:
                        raise
                    # 连接断开只补发一次最终音频，服务不执行动作。鉴权、过载和非法响应不重试。
                    self.fallback = True
            if self._final is None:
                while await self._queue.get() is not None:
                    pass
            pcm = self._audio()

            async def chunks():
                for i in range(0, len(pcm), CHUNK_BYTES):
                    yield pcm[i : i + CHUNK_BYTES].tobytes()

            headers = {"Content-Type": "application/octet-stream", "Content-Length": str(len(pcm))}
            async with session.post(
                self.owner.url, data=chunks(), headers=headers, allow_redirects=False
            ) as resp:
                if resp.status != 200:
                    raise _http_error(resp.status)
                body = bytearray()
                async for chunk in resp.content.iter_chunked(8192):
                    body.extend(chunk)
                    if len(body) > CHUNK_BYTES:
                        raise RemoteError("invalid ASR response length")
                self._result.set_result(_parse(bytes(body), len(pcm) // 2))

    async def _stream(self, ws: aiohttp.ClientWebSocketResponse) -> Transcript:
        import aiohttp

        sent = bytearray()
        candidate = None
        while True:
            item = await self._queue.get()
            if isinstance(item, bytes):
                candidate = None  # 换气后又开口，作废之前的结果，保留句中的停顿
                sent.extend(item)
                await _send(ws, item)
                continue
            if item is None:
                pcm = self._audio()
                if sent != pcm[: len(sent)]:
                    raise RemoteError("ASR audio prefix mismatch")
                if candidate is not None and len(sent) == len(pcm):
                    self.reused = True
                    return candidate
                await _send(ws, pcm[len(sent) :])  # 强制截断时补齐最后一帧
                samples = len(pcm) // 2
            else:
                if item != self._samples or self.previews >= MAX_PREVIEWS:
                    continue  # 建连或前一次推理期间又开口，略过已经过期的试算
                self.previews += 1
                samples = item
            await ws.send_json({"op": "recognize", "samples": samples})
            msg = await asyncio.wait_for(ws.receive(), self.owner.cfg.timeout)
            if msg.type != aiohttp.WSMsgType.TEXT:
                raise ConnectionError
            candidate = _parse(msg.data, samples)
            if item is None:
                return candidate
            self.ready = self._final is None


async def _send(ws: aiohttp.ClientWebSocketResponse, data: bytes | memoryview) -> None:
    for i in range(0, len(data), CHUNK_BYTES):
        await ws.send_bytes(data[i : i + CHUNK_BYTES])
