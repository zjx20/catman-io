"""远端 ASR 的单句协议、旧版地址发现和整句 HTTP 补发。"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING

from catman_io.config import RemoteAsrConfig
from catman_io.voice import (
    Disconnected,
    Endpoint,
    RemoteError,
    RemoteUnavailable,
    VoiceDiscovery,
    discover,
    io_timeout,
    read_body,
)
from catman_io.voice_transport import VoiceConnection, VoiceTransport

from .protocol import CHUNK_BYTES, MODEL

if TYPE_CHECKING:
    import aiohttp
    from yarl import URL


class Connection(VoiceConnection):
    """ASR 每个请求只接受一条文本回复，空闲时只处理心跳。"""

    label = "ASR"
    reply: asyncio.Future[str | RemoteError] | None = None
    received_at: float = 0.0

    async def receive(self, data: str | bytes | RemoteError) -> None:
        if isinstance(data, bytes):
            raise RemoteError("invalid ASR WebSocket frame")
        if self.reply is None or self.reply.done():
            if not isinstance(data, RemoteError):
                raise RemoteError("unexpected ASR message")
            return
        self.received_at = time.monotonic()
        self.reply.set_result(data)

    async def send(self, pcm: bytes | memoryview) -> None:
        self.check()
        async with io_timeout(self.timeout):
            for i in range(0, len(pcm), CHUNK_BYTES):
                await self.ws.send_bytes(pcm[i : i + CHUNK_BYTES])

    async def request(self, message: dict) -> str:
        self.check()
        self.reply = asyncio.get_running_loop().create_future()
        try:
            async with io_timeout(self.timeout):
                await self.ws.send_json(message)
                data = await self.reply
            if isinstance(data, RemoteError):
                raise data
            return data
        finally:
            self.reply = None


class RemoteTransport(VoiceTransport[Connection]):
    def __init__(self, cfg: RemoteAsrConfig, directory: VoiceDiscovery | None = None):
        super().__init__(Connection, cfg.timeout, cfg.token_env, directory)
        self.cfg = cfg
        self.discovery = (
            self.auth.configured(cfg.discovery_url, "asr.remote.discovery_url")
            if cfg.discovery_url and not directory
            else None
        )
        self.dynamic = bool(self.discovery or directory)
        self.static = None if self.dynamic else self.auth.configured(cfg.url, "asr.remote.url")
        self.fixed = (
            self.auth.configured(cfg.fallback_url, "asr.remote.fallback_url") if cfg.fallback_url else None
        )

    async def endpoint(self, session: aiohttp.ClientSession, *, refresh: bool) -> Endpoint:
        if self.directory:
            return await self.directory.resolve(session, self.name, refresh=refresh)
        if self.discovery:
            result = await discover(session, self.discovery)
            return self.auth.endpoint(result, self.discovery, expected=MODEL)
        assert self.static is not None
        return Endpoint(self.static, MODEL)

    def fallback(self, error: RemoteError, *, retry_http: bool, streaming: bool) -> URL | None:
        if not isinstance(error, RemoteUnavailable) or self.cfg.fallback_url == "":
            return None
        if self.fixed:
            return self.fixed
        if not retry_http:
            return None  # Live 快速切换，未显式配置固定入口时不要多等一次
        if self.directory:
            return None  # 统一入口不约定 HTTP 识别路径，只用显式指定的备用地址
        if self.discovery:
            return self.discovery.parent / "v1" / "asr"
        return self.static if streaming and isinstance(error, Disconnected) else None

    async def post(self, pcm: memoryview, url: URL | None = None) -> tuple[bytes, str, float]:
        async def chunks():
            for i in range(0, len(pcm), CHUNK_BYTES):
                yield pcm[i : i + CHUNK_BYTES].tobytes()

        headers = {"Content-Type": "application/octet-stream", "Content-Length": str(len(pcm))}
        async with self.auth.session(self.timeout) as session:
            if url is not None:
                # 显式备用地址可能由另一种模型服务，本身没有独立发现结果。
                endpoint = Endpoint(url, "" if self.directory else MODEL)
            elif self.loop is None:
                endpoint = await self.endpoint(session, refresh=True)
            else:
                endpoint = (await self.connection()).endpoint
            async with session.post(
                endpoint.url, data=chunks(), headers=headers, allow_redirects=False
            ) as resp:
                # 收完响应体即截止，不能把 HTTP 会话清理耗时算作声纹可用的时间。
                return await read_body(resp), endpoint.model, time.monotonic()
