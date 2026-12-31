"""Voice v1 合成客户端。独立长连接串行合成，按块交给播放器，打断时先停本机。"""

from __future__ import annotations

import asyncio
import concurrent.futures
import itertools
import json
import logging
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from catman_io.audio.frames import SAMPLE_RATE
from catman_io.config import RemoteTtsConfig, TtsConfig
from catman_io.voice import (
    Credentials,
    Endpoint,
    RemoteError,
    RemoteUnavailable,
    VoiceDiscovery,
    io_timeout,
    safe_error,
)
from catman_io.voice_transport import VoiceConnection, VoiceTransport

from .protocol import MAX_SAMPLES, MAX_TEXT

if TYPE_CHECKING:
    import aiohttp

    from .edge import EdgeTTS

log = logging.getLogger(__name__)
AudioCallback = Callable[[np.ndarray], None]
_CANCEL_TIMEOUT = 0.5


class TtsConnection(VoiceConnection):
    label = "TTS"
    inbox: asyncio.Queue[str | bytes | RemoteError] | None = None

    async def receive(self, data: str | bytes | RemoteError) -> None:
        if self.inbox is not None:
            await self.inbox.put(data)
        elif not isinstance(data, RemoteError):
            raise RemoteError("unexpected TTS message")


class TtsTransport(VoiceTransport[TtsConnection]):
    def __init__(self, cfg: TtsConfig, directory: VoiceDiscovery | None):
        super().__init__(TtsConnection, cfg.timeout, cfg.remote.token_env, directory)
        self.static = None if directory else self.auth.configured(cfg.remote.url, "tts.remote.url")

    async def endpoint(self, session: aiohttp.ClientSession, *, refresh: bool) -> Endpoint:
        if self.directory:
            return await self.directory.resolve(session, self.name, refresh=refresh)
        assert self.static is not None
        return Endpoint(self.static, "")


class _Reply:
    """严格按 start、PCM、终态消费。所有缓冲均只属于这一句。"""

    def __init__(self, key: str, cfg: RemoteTtsConfig, auth: Credentials, play: AudioCallback | None):
        self.key = key
        self.cfg = cfg
        self.auth = auth
        self.play = play
        self.start_bytes = 2 * (cfg.startup_buffer_ms * SAMPLE_RATE // 1000)
        self.pcm = bytearray()
        self.sent = 0
        self.started = self.finished = False

    def emit(self) -> None:
        if self.play and (self.sent or self.finished or len(self.pcm) >= self.start_bytes):
            if len(self.pcm) > self.sent:
                # 独立的底层数据，不能让已入队的数组引用还要扩展的 bytearray。
                part = self.pcm[self.sent :]
                self.sent = len(self.pcm)
                self.play(np.frombuffer(part, dtype="<i2"))

    def accept(self, data: str | bytes | RemoteError, model: str, *, cancelling: bool = False) -> None:
        if isinstance(data, RemoteError):
            raise data
        if isinstance(data, bytes):
            if not self.started or not data or len(data) % 2 or len(self.pcm) + len(data) > 2 * MAX_SAMPLES:
                raise RemoteError("invalid TTS audio")
            self.pcm.extend(data)
            if not cancelling:
                self.emit()
            return
        try:
            message = json.loads(data)
        except (ValueError, RecursionError):
            raise RemoteError("invalid TTS message") from None
        if not isinstance(message, dict) or message.get("id") != self.key:
            raise RemoteError("unexpected TTS response")
        op = message.get("op")
        if op == "start" and not self.started:
            self.auth.model(message.get("model"), model)
            voice = message.get("voice")
            if (
                not isinstance(voice, str)
                or not voice.strip()
                or (self.cfg.voice and voice != self.cfg.voice)
                or message.get("format") != "s16le"
                or type(message.get("rate")) is not int
                or message["rate"] != SAMPLE_RATE
                or type(message.get("channels")) is not int
                or message["channels"] != 1
            ):
                raise RemoteError("invalid TTS audio format or voice")
            self.auth.check_public(voice, "TTS")
            self.started = True
        elif op == "done" and self.pcm:
            if type(message.get("samples")) is not int or message["samples"] * 2 != len(self.pcm):
                raise RemoteError("invalid TTS sample count")
            self.finished = True
            if not cancelling:
                self.emit()
        elif op == "cancelled" and cancelling:
            self.finished = True
        elif op == "error":
            code = message.get("code")
            if code in ("busy", "inference_failed"):
                self.finished = True
                raise RemoteUnavailable("TTS service unavailable")
            if code in ("invalid_request", "text_too_long", "empty_audio", "audio_too_long"):
                self.finished = True
            raise RemoteError("TTS server rejected the request")
        else:
            raise RemoteError("unexpected TTS event")


class RemoteTTS:
    """同步播报和异步 Live 共用一条合成连接。只在获准且本句从未交付音频时切换 Edge。"""

    def __init__(
        self, cfg: TtsConfig, *, directory: VoiceDiscovery | None = None, fallback: EdgeTTS | None = None
    ):
        self.cfg = cfg
        self.transport = TtsTransport(cfg, directory)
        self.fallback = fallback
        self._ids = itertools.count(1)
        self._sync: concurrent.futures.Future | None = None

    def start(self) -> None:
        self.transport.start()

    def cancel(self) -> None:
        # Live 的异步请求跟随调用方任务取消。同步播报由帧线程显式打断。
        task = self._sync
        if task is not None:
            task.cancel()

    def close(self) -> None:
        self.cancel()
        self.transport.close()

    def _submit(self, text: str, on_audio: AudioCallback | None) -> concurrent.futures.Future:
        loop = self.transport.start()
        return asyncio.run_coroutine_threadsafe(self._synthesize(text.strip(), on_audio), loop)

    def synthesize(
        self,
        text: str,
        *,
        on_audio: AudioCallback | None = None,
        cancelled: threading.Event | None = None,
    ) -> np.ndarray:
        if cancelled is not None and cancelled.is_set():
            raise RemoteError("TTS cancelled")
        task = self._sync = self._submit(text, on_audio)
        if cancelled is not None and cancelled.is_set():
            task.cancel()  # 防止帧线程在提交任务前一刻已经取消本轮
        try:
            return task.result(timeout=self.cfg.timeout + _CANCEL_TIMEOUT + 1)
        except concurrent.futures.TimeoutError:
            task.cancel()
            raise RemoteUnavailable("TTS timeout") from None
        except concurrent.futures.CancelledError:
            raise RemoteError("TTS cancelled") from None
        finally:
            self._sync = None

    async def synthesize_async(
        self, text: str, *, cache: bool = False, on_audio: AudioCallback | None = None
    ) -> np.ndarray:
        """与 Edge 保持相同调用约定。远端动态语音只在本次请求的内存里保留。"""
        return await asyncio.wrap_future(self._submit(text, on_audio))

    async def _synthesize(self, text: str, play: AudioCallback | None) -> np.ndarray:
        if not text:
            return np.zeros(0, np.int16)
        if len(text) > MAX_TEXT or not any(c.isalnum() for c in text):
            raise RemoteError("invalid TTS text")
        reply = _Reply(f"r{next(self._ids)}", self.cfg.remote, self.transport.auth, play)
        try:
            async with io_timeout(self.cfg.timeout):
                try:
                    await self._request(text, reply)
                    return np.frombuffer(reply.pcm, dtype="<i2")
                except RemoteUnavailable:
                    if reply.sent or self.fallback is None or not self.cfg.remote.fallback_to_edge:
                        raise
                    log.warning("TTS temporarily unavailable, switching to Edge before playback")
                    return await self.fallback.synthesize_async(text, cache=False, on_audio=play)
        except Exception as exc:
            raise safe_error(exc, "TTS") from None

    async def _request(self, text: str, reply: _Reply) -> None:
        cfg = self.cfg.remote
        command = {"op": "synthesize", "id": reply.key, "text": text, "lang": cfg.lang}
        if cfg.voice:
            command["voice"] = cfg.voice
        async with self.transport.serial:
            link = None
            try:
                async with io_timeout(cfg.first_audio_timeout):
                    link = await self.transport.connection()
                    inbox = link.inbox = asyncio.Queue(maxsize=8)
                    await link.ws.send_json(command)
                    while not reply.pcm:  # 元数据不能解除首个音频包的超时
                        reply.accept(await inbox.get(), link.endpoint.model)
                while not reply.finished:
                    async with io_timeout(cfg.packet_timeout):
                        reply.accept(await inbox.get(), link.endpoint.model)
            except (asyncio.CancelledError, asyncio.TimeoutError) as exc:
                if link is not None and not reply.finished:
                    await self._cancel(link, reply)
                if isinstance(exc, asyncio.CancelledError):
                    raise
                raise RemoteUnavailable("TTS timeout") from None
            except Exception as exc:
                error = safe_error(exc, "TTS")
                if link is not None and not reply.finished:
                    self.transport.discard(link, error)
                raise error from None
            finally:
                if link is not None:
                    if reply.finished and link.inbox and not link.inbox.empty():
                        self.transport.discard(link, RemoteError("unexpected trailing TTS message"))
                    link.inbox = None

    async def _cancel(self, link: TtsConnection, reply: _Reply) -> None:
        """取消后仍然收完唯一终态。done 可能与 cancel 擦肩而过，旧音频一律丢弃。"""
        assert link.inbox is not None
        try:
            async with io_timeout(_CANCEL_TIMEOUT):
                await link.ws.send_json({"op": "cancel", "id": reply.key})
                while not reply.finished:
                    reply.accept(await link.inbox.get(), link.endpoint.model, cancelling=True)
        except asyncio.CancelledError:
            # 单句总超时可能打断取消确认。尚未收齐终态的连接禁止交给下一句。
            self.transport.discard(link)
            raise
        except Exception:
            self.transport.discard(link)
