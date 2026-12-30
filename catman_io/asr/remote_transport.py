"""远端 ASR 的地址发现、鉴权、HTTP 与 WebSocket 连接管理。网络仅在 I/O 线程或整句诊断时运行。"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import sys
import threading
from contextlib import suppress
from typing import TYPE_CHECKING
from urllib.parse import quote, urlsplit

from catman_io.config import ConfigError, RemoteAsrConfig

from .protocol import CHUNK_BYTES, HEARTBEAT_SECONDS, MODEL, read_token

if TYPE_CHECKING:
    import aiohttp
    from yarl import URL

log = logging.getLogger(__name__)


class RemoteError(RuntimeError):
    """只带可公开的原因，不转发响应正文、URL、请求头或异常上下文。"""


class RemoteUnavailable(RemoteError):
    """网络或推理服务不可用，语音流水线可改走 Live。"""


class Disconnected(RemoteUnavailable):
    """传输中断。旧静态模式允许用 HTTP 补发一次已收口的音频。"""


def _http_error(status: int) -> RemoteError:
    error = RemoteUnavailable if status in (408, 429) or 500 <= status < 600 else RemoteError
    return error(f"HTTP {status}")


def safe_error(exc: BaseException) -> RemoteError:
    import aiohttp

    if isinstance(exc, RemoteError):
        return type(exc)(str(exc))
    if isinstance(exc, aiohttp.WSServerHandshakeError):
        return _http_error(exc.status)
    if isinstance(exc, asyncio.TimeoutError):
        return RemoteUnavailable("ASR timeout")
    if isinstance(exc, (OSError, aiohttp.ClientConnectionError, aiohttp.ClientPayloadError)):
        return Disconnected(f"ASR connection failed ({type(exc).__name__})")
    return RemoteError(f"remote ASR failed ({type(exc).__name__})")


def _url(value: str, *, local: bool) -> URL:
    from yarl import URL

    try:
        if not isinstance(value, str) or any(c in value for c in ("?", "#", "\\")):
            raise ValueError
        if any(c.isspace() or not c.isprintable() for c in value):
            raise ValueError
        # 在 URL 规范化前检查原始 authority，以免空用户名或非法转义被悄悄吞掉。
        parts = urlsplit(value)
        if not parts.netloc or "@" in parts.netloc or "%" in parts.netloc or parts.netloc.endswith(":"):
            raise ValueError
        url = URL(value)
        if not url.host or not url.port or parts.port == 0:
            raise ValueError
        # IPv6 字面地址已由 urlsplit 校验，域名按 IDNA 转换后的标签检查。
        host = url.raw_host.removesuffix(".") if url.raw_host else ""
        if ":" not in host and (
            len(host) > 253
            or any(
                not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label) for label in host.split(".")
            )
        ):
            raise ValueError
        if url.scheme != "https" and not (
            local and url.scheme == "http" and url.host in ("127.0.0.1", "localhost", "::1")
        ):
            raise ValueError
        if re.search(r"%(?![0-9a-fA-F]{2})", parts.path):
            raise ValueError
        # 网关返回的路径可能带已转义的路由参数，保留其转义形式。
        return url.with_path(quote(parts.path, safe="/%:@!$&'()*+,;="), encoded=True)
    except (ValueError, TypeError):
        raise RemoteError("invalid ASR endpoint URL") from None


def _configured_url(value: str, name: str) -> URL:
    try:
        return _url(value, local=True)
    except RemoteError:
        raise ConfigError(
            f"asr.remote.{name} requires HTTPS or loopback HTTP without credentials, query or fragment"
        ) from None


async def _reject_redirect(*args) -> None:
    raise RemoteError("ASR redirects are not allowed")


async def _body(resp: aiohttp.ClientResponse) -> bytes:
    if resp.status != 200:
        raise _http_error(resp.status)
    body = bytearray()
    async for chunk in resp.content.iter_chunked(8192):
        body.extend(chunk)
        if len(body) > CHUNK_BYTES:
            raise RemoteError("invalid ASR response length")
    return bytes(body)


def _backoff(failures: int) -> float:
    return random.uniform(0.5, 1.0) * min(30.0, 0.5 * 2 ** min(failures, 6))


def io_timeout(seconds: float):
    # 在当前任务内限时。Python 3.10/3.11 的 wait_for 在子任务恰好完成时可能吞掉外部取消。
    if sys.version_info >= (3, 11):
        return asyncio.timeout(seconds)
    from async_timeout import timeout  # Python 3.10 的 aiohttp 依赖，按需加载

    return timeout(seconds)


class Connection:
    """单一读者始终处理心跳。业务层串行请求，任何时刻最多允许一个待收的应答。"""

    def __init__(self, ws: aiohttp.ClientWebSocketResponse, url: URL, timeout: float):
        self.ws = ws
        self.url = url
        self.timeout = timeout
        self.reply: asyncio.Future[str | RemoteError] | None = None
        self.error: RemoteError | None = None
        self.reconnect_now = False
        self.reader = asyncio.create_task(self._read())

    async def _read(self) -> None:
        import aiohttp

        try:
            while True:
                msg = await self.ws.receive()
                if msg.type == aiohttp.WSMsgType.BINARY or isinstance(msg.data, aiohttp.WebSocketError):
                    raise RemoteError("invalid ASR WebSocket frame")
                if msg.type != aiohttp.WSMsgType.TEXT:
                    raise Disconnected("ASR socket closed")
                if self.reply is None or self.reply.done():
                    raise RemoteError("unexpected ASR message")
                self.reply.set_result(msg.data)
        except Exception as exc:
            self.error = safe_error(exc)
            if self.reply is not None and not self.reply.done():
                self.reply.set_result(self.error)

    def check(self) -> None:
        if self.error:
            raise safe_error(self.error)
        if self.ws.closed or self.reader.done():
            raise Disconnected("ASR socket closed")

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


class RemoteTransport:
    """管理一条直连。地址只与活动连接同寿命。单独使用 HTTP 诊断无需维护后台线程。"""

    def __init__(self, cfg: RemoteAsrConfig):
        try:
            import aiohttp  # noqa: F401
        except ImportError:
            raise RuntimeError("remote ASR requires pip install 'catman-io[remote]'") from None
        self.cfg = cfg
        self.discovery = _configured_url(cfg.discovery_url, "discovery_url") if cfg.discovery_url else None
        self.static = None if self.discovery else _configured_url(cfg.url, "url")
        self.fixed = _configured_url(cfg.fallback_url, "fallback_url") if cfg.fallback_url else None
        try:
            self._token = read_token(cfg.token_env)
        except ValueError as exc:
            raise ConfigError(str(exc)) from None
        for url in (self.discovery, self.static, self.fixed):
            if url and (self._token in str(url) or self._token in url.path):
                raise ConfigError("ASR credentials are not allowed in URLs")
        self.serial = asyncio.Lock()
        self._settled = asyncio.Event()
        self._link: Connection | None = None
        self._error: RemoteError | None = None
        self._thread: threading.Thread | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self._closed = False

    def check_public(self, text: str) -> None:
        """拒绝把上游意外回显的凭据带进转写、字幕和日志。"""
        if self._token in text:
            raise RemoteError("invalid ASR response")

    def _session(self) -> aiohttp.ClientSession:
        import aiohttp

        trace = aiohttp.TraceConfig()
        trace.on_request_redirect.append(_reject_redirect)
        return aiohttp.ClientSession(
            headers={"Authorization": f"Bearer {self._token}", "Accept-Encoding": "identity"},
            timeout=aiohttp.ClientTimeout(total=self.cfg.timeout),
            trace_configs=[trace],
            trust_env=False,
            auto_decompress=False,
            cookie_jar=aiohttp.DummyCookieJar(),
            connector=aiohttp.TCPConnector(use_dns_cache=False),
        )

    async def _discover(self, session: aiohttp.ClientSession) -> URL:
        if self.static is not None:
            return self.static
        assert self.discovery is not None
        async with session.get(self.discovery, allow_redirects=False) as resp:
            body = await _body(resp)
        try:
            result = json.loads(body)
        except (ValueError, RecursionError):
            raise RemoteError("invalid ASR discovery response") from None
        if not isinstance(result, dict) or result.get("status") != "ok" or result.get("model") != MODEL:
            raise RemoteError("invalid ASR discovery response")
        # 仅在发现服务本身就是本机 HTTP 时接受回环测试地址。线上不允许降级为明文。
        url = _url(result.get("url"), local=self.discovery.scheme == "http")
        self.check_public(str(url))
        self.check_public(url.path)
        return url

    def fallback(self, error: RemoteError, *, retry_http: bool, streaming: bool) -> URL | None:
        if not isinstance(error, RemoteUnavailable) or self.cfg.fallback_url == "":
            return None
        if self.fixed:
            return self.fixed
        if not retry_http:
            return None  # Live 快速切换，未显式配置固定入口时不要多等一次
        if self.discovery:
            return self.discovery.parent / "v1" / "asr"
        return self.static if streaming and isinstance(error, Disconnected) else None

    async def post(self, pcm: memoryview, url: URL | None = None) -> bytes:
        async def chunks():
            for i in range(0, len(pcm), CHUNK_BYTES):
                yield pcm[i : i + CHUNK_BYTES].tobytes()

        headers = {"Content-Type": "application/octet-stream", "Content-Length": str(len(pcm))}
        async with self._session() as session:
            if url is None:
                url = await self._discover(session) if self.loop is None else (await self.connection()).url
            async with session.post(url, data=chunks(), headers=headers, allow_redirects=False) as resp:
                return await _body(resp)

    def start(self) -> asyncio.AbstractEventLoop:
        if self._closed:
            raise RemoteError("ASR recognizer closed")
        if self.loop is None:
            self.loop = asyncio.new_event_loop()
            self._thread = threading.Thread(target=self._work, name="remote-asr", daemon=True)
            self._thread.start()
        return self.loop

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.loop and self._thread:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self._thread.join(timeout=3.0)

    def _work(self) -> None:
        loop = self.loop
        assert loop is not None
        asyncio.set_event_loop(loop)
        maintainer = loop.create_task(self._maintain())
        try:
            loop.run_forever()
        finally:
            # 这是识别器独占的事件循环，退出时也要收好尚未完成的握手、收发和单句任务。
            tasks = asyncio.all_tasks(loop) | {maintainer}
            for task in tasks:
                task.cancel()
            loop.run_until_complete(asyncio.gather(*tasks, return_exceptions=True))
            loop.run_until_complete(loop.shutdown_asyncgens())
            loop.close()

    async def connection(self) -> Connection:
        await self._settled.wait()
        if self._error:
            raise safe_error(self._error)
        if self._link is None:
            raise Disconnected("ASR socket closed")
        self._link.check()
        return self._link

    def discard(self, link: Connection, error: RemoteError | None = None) -> None:
        """只能丢弃本句使用的连接，绝不影响后台刚换好的新实例。"""
        if link is self._link:
            self._settled.clear()
            link.error = error
            link.reconnect_now = error is None  # 主动取消无需等待退避
            link.reader.cancel()

    async def _connect(self, session: aiohttp.ClientSession) -> Connection:
        url = await self._discover(session)
        ws = await session.ws_connect(url, heartbeat=HEARTBEAT_SECONDS, max_msg_size=CHUNK_BYTES)
        return Connection(ws, url, self.cfg.timeout)

    async def _maintain(self) -> None:
        import aiohttp

        failures = 0
        async with self._session() as session:
            while not self._closed:
                self._settled.clear()
                self._error = None
                try:
                    async with io_timeout(self.cfg.timeout):
                        link = await self._connect(session)
                except Exception as exc:
                    self._error = safe_error(exc)
                    self._settled.set()
                    # 重建窗口中，网关可能短暂返回已经下线的实例。仅刷新发现，不转发这句音频。
                    stale = (
                        self.discovery is not None
                        and isinstance(exc, aiohttp.WSServerHandshakeError)
                        and exc.status in (404, 410)
                    )
                    if not stale and not isinstance(self._error, RemoteUnavailable):
                        # 发现、鉴权或握手协议错误需要修正配置，禁止反复尝试或转发音频。
                        log.error("ASR connection rejected: %s", self._error)
                        return
                else:
                    self._link = link
                    self._settled.set()
                    started = asyncio.get_running_loop().time()
                    try:
                        await asyncio.wait({link.reader})
                    finally:
                        self._settled.clear()
                        self._link = None
                        link.reader.cancel()
                        with suppress(Exception):
                            async with io_timeout(0.5):
                                await link.ws.close()
                    if link.reconnect_now:
                        failures = 0
                        continue
                    if asyncio.get_running_loop().time() - started >= HEARTBEAT_SECONDS:
                        failures = 0
                    self._error = link.error or Disconnected("ASR socket closed")
                    # 本句已经拿到原始错误。下一句先等新连接，握手失败再明确报告。
                delay = _backoff(failures)
                failures += 1
                log.warning("ASR unavailable: %s; reconnecting in %.1fs", self._error, delay)
                await asyncio.sleep(delay)
