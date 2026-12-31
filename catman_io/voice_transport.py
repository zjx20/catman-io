"""ASR、TTS 和声纹各自独占 I/O 线程和长连接，只共用发现结果与传输规则。"""

from __future__ import annotations

import asyncio
import logging
import random
import threading
from contextlib import suppress
from typing import TYPE_CHECKING, Generic, TypeVar

from catman_io.voice import (
    Credentials,
    Disconnected,
    Endpoint,
    RemoteError,
    RemoteUnavailable,
    VoiceDiscovery,
    io_timeout,
    require_remote,
    safe_error,
)
from catman_io.voice_protocol import CHUNK_BYTES, HEARTBEAT_SECONDS

if TYPE_CHECKING:
    import aiohttp

log = logging.getLogger(__name__)


def _backoff(failures: int) -> float:
    return random.uniform(0.5, 1.0) * min(30.0, 0.5 * 2 ** min(failures, 6))


class VoiceConnection:
    """持续接收心跳。两种协议独立决定哪些数据帧属于本次请求。"""

    label: str

    def __init__(self, ws: aiohttp.ClientWebSocketResponse, endpoint: Endpoint, timeout: float):
        self.ws, self.endpoint, self.timeout = ws, endpoint, timeout
        self.error: RemoteError | None = None
        self.reconnect_now = False
        self.replaced = False
        self.reader = asyncio.create_task(self._read())

    async def receive(self, data: str | bytes | RemoteError) -> None:
        raise NotImplementedError

    async def _read(self) -> None:
        import aiohttp

        try:
            while True:
                msg = await self.ws.receive()
                if isinstance(msg.data, aiohttp.WebSocketError):
                    raise RemoteError(f"invalid {self.label} WebSocket frame")
                if msg.type not in (aiohttp.WSMsgType.TEXT, aiohttp.WSMsgType.BINARY):
                    raise Disconnected(f"{self.label} socket closed")
                if len(msg.data) > CHUNK_BYTES:
                    raise RemoteError(f"invalid {self.label} WebSocket frame length")
                await self.receive(msg.data)
                del msg  # 空闲期间不额外持有上一块音频或声纹响应
        except Exception as exc:
            self.error = safe_error(exc, self.label)
            await self.receive(self.error)

    def check(self) -> None:
        if self.error:
            raise safe_error(self.error)
        if self.ws.closed or self.reader.done():
            raise Disconnected(f"{self.label} socket closed")


Link = TypeVar("Link", bound=VoiceConnection)


class VoiceTransport(Generic[Link]):
    """启动时异步预连。句内串行，断开后退避重连，独立停机。"""

    def __init__(
        self,
        connection: type[Link],
        timeout: float,
        token_env: str,
        directory: VoiceDiscovery | None,
    ):
        require_remote()
        self._connection = connection
        self.label = connection.label
        self.name = self.label.lower()
        self.timeout = timeout
        self.directory = directory
        self.auth = directory.auth if directory else Credentials(token_env)
        self.dynamic = directory is not None
        self.serial = asyncio.Lock()
        self._settled = asyncio.Event()
        self._link: Link | None = None
        self._error: RemoteError | None = None
        self._thread: threading.Thread | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self._lock = threading.Lock()
        self._closed = False

    async def endpoint(self, session: aiohttp.ClientSession, *, refresh: bool) -> Endpoint:
        raise NotImplementedError

    def start(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._closed:
                raise RemoteError(f"{self.label} client closed")
            if self.loop is None:
                self.loop = asyncio.new_event_loop()
                self._thread = threading.Thread(target=self._work, name=f"remote-{self.name}", daemon=True)
                self._thread.start()
            return self.loop

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        if self.loop and self._thread:
            self.loop.call_soon_threadsafe(self.loop.stop)
            if self._thread is not threading.current_thread():
                self._thread.join(timeout=3.0)

    def _work(self) -> None:
        loop = self.loop
        assert loop is not None
        asyncio.set_event_loop(loop)
        maintainer = loop.create_task(self._maintain())
        try:
            loop.run_forever()
        finally:
            # 每个服务独占的事件循环，退出时也要收好尚未完成的握手、收发和单句任务。
            tasks = asyncio.all_tasks(loop) | {maintainer}
            for task in tasks:
                task.cancel()
            loop.run_until_complete(asyncio.gather(*tasks, return_exceptions=True))
            loop.run_until_complete(loop.shutdown_asyncgens())
            loop.close()

    async def connection(self) -> Link:
        await self._settled.wait()
        return self.connected()

    def connected(self) -> Link:
        """在所属 I/O 线程取已有连接。允许像声纹这样的可选请求直接放弃。"""
        if self._error:
            raise safe_error(self._error)
        if self._link is None or not self._settled.is_set():
            raise Disconnected(f"{self.label} socket closed")
        self._link.check()
        return self._link

    def discard(self, link: Link, error: RemoteError | None = None) -> None:
        """只能丢弃本句使用的连接，绝不影响后台刚换好的新实例。"""
        if link is self._link:
            self._settled.clear()
            link.error = error
            link.reconnect_now = error is None  # 主动取消无需等待退避
            link.reader.cancel()

    async def _handover(self, link: Link) -> None:
        assert self.directory
        await self.directory.changed(self.name, link.endpoint, self.serial)
        link.replaced = True
        self.discard(link)

    async def _serve(self, link: Link) -> None:
        self._link = link
        self._settled.set()
        handover = asyncio.create_task(self._handover(link)) if self.directory else None
        try:
            await asyncio.wait({link.reader})
        finally:
            self._settled.clear()
            self._link = None
            if handover:
                handover.cancel()
                await asyncio.gather(handover, return_exceptions=True)
            link.reader.cancel()
            with suppress(Exception):
                async with io_timeout(0.5):
                    await link.ws.close()

    async def _maintain(self) -> None:
        import aiohttp

        failures = 0
        refresh = False  # 首次查询与另一条连接共享，之后每次掉线重查
        async with self.auth.session(self.timeout) as session:
            while not self._closed:
                self._settled.clear()
                self._error = None
                try:
                    async with io_timeout(self.timeout):
                        endpoint = await self.endpoint(session, refresh=refresh)
                        # 部分 aiohttp 版本把恰好达到上限的帧也判为超长。
                        ws = await session.ws_connect(
                            endpoint.url, heartbeat=HEARTBEAT_SECONDS, max_msg_size=CHUNK_BYTES + 1
                        )
                except Exception as exc:
                    self._error = safe_error(exc, self.label)
                    self._settled.set()
                    # 实例更新时旧地址可能返回 404 或 410。仅刷新发现，不能转发本次请求。
                    stale = (
                        self.dynamic
                        and isinstance(exc, aiohttp.WSServerHandshakeError)
                        and exc.status in (404, 410)
                    )
                    if not stale and not isinstance(self._error, RemoteUnavailable):
                        log.error("%s connection rejected: %s", self.label, self._error)
                        return
                else:
                    link = self._connection(ws, endpoint, self.timeout)
                    started = asyncio.get_running_loop().time()
                    await self._serve(link)
                    if link.reconnect_now:
                        refresh = not link.replaced  # 另一条链路已发现新实例时直接使用
                        failures = 0
                        continue
                    if asyncio.get_running_loop().time() - started >= HEARTBEAT_SECONDS:
                        failures = 0
                    self._error = link.error or Disconnected(f"{self.label} socket closed")
                refresh = True
                delay = _backoff(failures)
                failures += 1
                log.warning("%s unavailable: %s; reconnecting in %.1fs", self.label, self._error, delay)
                await asyncio.sleep(delay)
