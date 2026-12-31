"""声纹长连接只在唤醒和本机登记时发送音频。已错过的请求不重传、不排队。"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import time
from concurrent.futures import Future
from dataclasses import dataclass

import numpy as np

from catman_io.config import Config
from catman_io.voice import Endpoint, RemoteError, RemoteUnavailable, VoiceDiscovery, io_timeout, safe_error
from catman_io.voice_transport import VoiceConnection, VoiceTransport

from .profiles import Member, Profiles
from .protocol import ID_BYTES, MAX_SAMPLES, MIN_SAMPLES, MODEL, decode

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Match:
    member: Member | None
    ready_at: float


class Connection(VoiceConnection):
    label = "Speaker"
    reply: asyncio.Future[str | RemoteError] | None = None

    async def receive(self, data: str | bytes | RemoteError) -> None:
        if isinstance(data, bytes):
            raise RemoteError("invalid speaker frame")
        if self.reply is None or self.reply.done():
            if not isinstance(data, RemoteError):
                raise RemoteError("unexpected speaker message")
            return
        self.reply.set_result(data)

    async def extract(self, audio: np.ndarray) -> np.ndarray | None:
        request = secrets.token_bytes(ID_BYTES)
        self.reply = asyncio.get_running_loop().create_future()
        try:
            async with io_timeout(self.timeout):
                await self.ws.send_bytes(request + audio.astype("<i2", copy=False).tobytes())
                data = await self.reply
        finally:
            self.reply = None
        if isinstance(data, RemoteError):
            raise data
        try:
            result = json.loads(data)
            if (
                not isinstance(result, dict)
                or result.get("model") != MODEL
                or result.get("id") != request.hex()
                or type(result.get("samples")) is not int
                or result["samples"] != len(audio)
            ):
                raise ValueError
            if result.get("error") in ("busy", "no_voice", "inference_failed"):
                return None
            if "error" in result or result.get("op") != "result":
                raise ValueError
            return decode(result.get("embedding"))
        except (ValueError, RecursionError):
            raise RemoteError("invalid speaker response") from None


class SpeakerClient(VoiceTransport[Connection]):
    def __init__(self, cfg: Config, directory: VoiceDiscovery | None = None):
        if cfg.voice.discovery_url and directory is None:
            directory = VoiceDiscovery(cfg.voice)
        super().__init__(Connection, cfg.voiceprint.timeout, cfg.voice.token_env, directory)
        self.static = None if directory else self.auth.configured(cfg.voiceprint.url, "voiceprint.url")
        self.profiles = Profiles(cfg)

    async def endpoint(self, session, *, refresh: bool) -> Endpoint:
        if self.directory is None:
            assert self.static is not None
            return Endpoint(self.static, MODEL)
        endpoint = await self.directory.resolve(session, self.name, refresh=refresh)
        if endpoint.model != MODEL:
            raise RemoteUnavailable("incompatible speaker model")
        return endpoint

    async def _extract(self, audio: np.ndarray, *, enrollment: bool) -> np.ndarray | None:
        if audio.ndim != 1 or not MIN_SAMPLES <= len(audio) <= MAX_SAMPLES or self.serial.locked():
            return None
        async with self.serial:
            try:
                if enrollment:
                    async with io_timeout(self.timeout):
                        link = await self.connection()
                else:
                    link = self.connected()
            except (RemoteError, asyncio.TimeoutError):
                return None
            try:
                return await link.extract(audio)
            except Exception as exc:
                self.discard(link, safe_error(exc, self.label))
                return None

    async def _identify(self, audio: np.ndarray) -> Match:
        member = None
        vector = await self._extract(audio, enrollment=False)
        if vector is not None:
            try:
                member = self.profiles.match(vector)
            except Exception as exc:
                log.warning("speaker match unavailable (%s)", type(exc).__name__)
        return Match(member, time.monotonic())

    def identify(self, audio: np.ndarray) -> Future[Match]:
        loop = self.start()
        return asyncio.run_coroutine_threadsafe(self._identify(audio), loop)

    def sample(self, audio: np.ndarray) -> Future[np.ndarray | None]:
        loop = self.start()
        return asyncio.run_coroutine_threadsafe(self._extract(audio, enrollment=True), loop)
