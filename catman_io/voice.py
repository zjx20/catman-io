"""设备侧的 Voice v1 服务发现与鉴权。只共享本条流水线的发现结果，不持久化地址。"""

from __future__ import annotations

import asyncio
import json
import re
import sys
import threading
from concurrent.futures import Future
from dataclasses import dataclass
from typing import TYPE_CHECKING
from urllib.parse import quote, urlsplit

from catman_io.config import ConfigError, VoiceConfig
from catman_io.voice_protocol import CHUNK_BYTES, MODEL_ID, read_token

if TYPE_CHECKING:
    import aiohttp
    from yarl import URL


class RemoteError(RuntimeError):
    """只带可公开的原因，不转发响应正文、URL、请求头或异常上下文。"""


class RemoteUnavailable(RemoteError):
    """网络或推理服务不可用，可按配置切换到备用服务。"""


class Disconnected(RemoteUnavailable):
    """传输中断。旧静态模式允许用 HTTP 补发一次已收口的音频。"""


def _http_error(status: int) -> RemoteError:
    error = RemoteUnavailable if status in (408, 429) or 500 <= status < 600 else RemoteError
    return error(f"HTTP {status}")


def safe_error(exc: BaseException, service: str = "ASR") -> RemoteError:
    import aiohttp

    if isinstance(exc, RemoteError):
        return type(exc)(str(exc))
    if isinstance(exc, aiohttp.WSServerHandshakeError):
        return _http_error(exc.status)
    if isinstance(exc, asyncio.TimeoutError):
        return RemoteUnavailable(f"{service} timeout")
    if isinstance(exc, (OSError, aiohttp.ClientConnectionError, aiohttp.ClientPayloadError)):
        return Disconnected(f"{service} connection failed ({type(exc).__name__})")
    return RemoteError(f"remote {service} failed ({type(exc).__name__})")


def endpoint_url(value: str, *, local: bool) -> URL:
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
        raise RemoteError("invalid voice endpoint URL") from None


def configured_url(value: str, name: str) -> URL:
    try:
        return endpoint_url(value, local=True)
    except RemoteError:
        raise ConfigError(
            f"{name} requires HTTPS or loopback HTTP without credentials, query or fragment"
        ) from None


async def _reject_redirect(*args) -> None:
    raise RemoteError("voice redirects are not allowed")


async def read_body(resp: aiohttp.ClientResponse) -> bytes:
    if resp.status != 200:
        raise _http_error(resp.status)
    body = bytearray()
    async for chunk in resp.content.iter_chunked(8192):
        body.extend(chunk)
        if len(body) > CHUNK_BYTES:
            raise RemoteError("invalid voice response length")
    return bytes(body)


def io_timeout(seconds: float):
    # 在当前任务内限时。Python 3.10/3.11 的 wait_for 在子任务恰好完成时可能吞掉外部取消。
    if sys.version_info >= (3, 11):
        return asyncio.timeout(seconds)
    from async_timeout import timeout  # Python 3.10 的 aiohttp 依赖，按需加载

    return timeout(seconds)


def require_remote() -> None:
    try:
        import aiohttp  # noqa: F401
    except ImportError:
        raise RuntimeError("remote voice requires pip install 'catman-io[remote]'") from None


@dataclass(frozen=True)
class Endpoint:
    url: URL
    model: str


class Credentials:
    """发现、直连和显式备用入口复用同一凭据。"""

    def __init__(self, token_env: str):
        try:
            self._token = read_token(token_env)
        except ValueError as exc:
            raise ConfigError(str(exc)) from None

    def check_public(self, text: str, service: str) -> None:
        if self._token in text:
            raise RemoteError(f"invalid {service} response")

    def configured(self, value: str, name: str) -> URL:
        url = configured_url(value, name)
        if self._token in str(url) or self._token in url.path:
            raise ConfigError("voice credentials are not allowed in URLs")
        return url

    def model(self, value: object, expected: str = "") -> str:
        # 模型标识可进入日志。只信任安全的短标识，且须与本次握手对应的发现结果一致。
        if (
            not isinstance(value, str)
            or not MODEL_ID.fullmatch(value)
            or (expected and value != expected)
        ):
            raise RemoteError("invalid voice model")
        self.check_public(value, "voice")
        return value

    def endpoint(self, value: object, discovery: URL, *, expected: str = "") -> Endpoint:
        if not isinstance(value, dict):
            raise RemoteError("invalid voice service entry")
        model = self.model(value.get("model"), expected)
        url = endpoint_url(value.get("url"), local=discovery.scheme == "http")
        self.check_public(str(url), "voice")
        self.check_public(url.path, "voice")
        return Endpoint(url, model)

    def session(self, timeout: float) -> aiohttp.ClientSession:
        import aiohttp

        trace = aiohttp.TraceConfig()
        trace.on_request_redirect.append(_reject_redirect)
        return aiohttp.ClientSession(
            headers={"Authorization": f"Bearer {self._token}", "Accept-Encoding": "identity"},
            timeout=aiohttp.ClientTimeout(total=timeout),
            trace_configs=[trace],
            trust_env=False,
            auto_decompress=False,
            cookie_jar=aiohttp.DummyCookieJar(),
            connector=aiohttp.TCPConnector(use_dns_cache=False),
        )


async def discover(session: aiohttp.ClientSession, url: URL) -> dict:
    async with session.get(url, allow_redirects=False) as resp:
        body = await read_body(resp)
    try:
        result = json.loads(body)
    except (ValueError, RecursionError):
        raise RemoteError("invalid voice discovery response") from None
    if not isinstance(result, dict) or result.get("status") != "ok":
        raise RemoteError("invalid voice discovery response")
    return result


Snapshot = dict[str, Endpoint | RemoteError]


class VoiceDiscovery:
    """各 I/O 线程共用一次查询。正常跨句不查，断线时重新查询，地址改变后在句间切换。"""

    def __init__(self, cfg: VoiceConfig):
        require_remote()
        self.auth = Credentials(cfg.token_env)
        self.url = self.auth.configured(cfg.discovery_url, "voice.discovery_url")
        self._lock = threading.Lock()
        self._query: Future[Snapshot | RemoteError] | None = None
        self._services: Snapshot = {}
        self._listeners: dict[asyncio.Event, asyncio.AbstractEventLoop] = {}

    async def _fetch(self, session: aiohttp.ClientSession) -> Snapshot:
        entries = (await discover(session, self.url)).get("services")
        if not isinstance(entries, dict):
            raise RemoteError("invalid voice services")
        services: Snapshot = {}
        for name in ("asr", "tts", "speaker"):
            if name not in entries:
                services[name] = RemoteUnavailable(f"{name.upper()} service unavailable")
                continue
            try:
                services[name] = self.auth.endpoint(entries[name], self.url)
            except RemoteError:
                # 单个服务配置错误不能阻止另一条链路建连。
                services[name] = RemoteError(f"invalid {name.upper()} discovery entry")
        return services

    async def resolve(self, session: aiohttp.ClientSession, name: str, *, refresh: bool) -> Endpoint:
        with self._lock:
            query = self._query
            owner = query is None or (refresh and query.done())
            if owner:
                self._query = query = Future()
        assert query is not None
        if owner:
            result: Snapshot | RemoteError = RemoteUnavailable("voice discovery interrupted")
            try:
                result = await self._fetch(session)
            except Exception as exc:
                result = safe_error(exc, "voice")
            finally:
                # 关闭发起查询的连接时也要释放另一方。不能在网络 I/O 期间持锁。
                with self._lock:
                    if isinstance(result, dict):
                        self._services = result
                        for event, loop in self._listeners.items():
                            loop.call_soon_threadsafe(event.set)
                    query.set_result(result)
        else:
            # 两个连接的超时预算可以不同，等待方取消不可取消共享查询。
            result = await asyncio.shield(asyncio.wrap_future(query))
        endpoint = result if isinstance(result, RemoteError) else result[name]
        if isinstance(endpoint, RemoteError):
            raise safe_error(endpoint)
        return endpoint

    async def changed(self, name: str, endpoint: Endpoint, serial: asyncio.Lock) -> None:
        """一直等到另一路发现新实例，并且本句已结束。网关本身出错时保留健康连接。"""
        notice = asyncio.Event()
        with self._lock:
            self._listeners[notice] = asyncio.get_running_loop()
        try:
            while True:
                notice.clear()
                with self._lock:
                    current = self._services.get(name)
                if current != endpoint:
                    async with serial:
                        with self._lock:
                            if self._services.get(name) != endpoint:
                                return
                await notice.wait()
        finally:
            with self._lock:
                del self._listeners[notice]
