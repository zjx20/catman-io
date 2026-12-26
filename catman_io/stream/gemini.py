"""Gemini Live 的 WebSocket 客户端。只上传单轮的 PCM，不发送唤醒前的录音。

Gemini 4 Live 使用 BidiGenerateContent，显式选择 Gemini Live 1 时使用 Live Interactions。
服务端既会返回二进制 JSON 也会返回文本 JSON。模型原声不播放，只取工具请求和转写。
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

from catman_io.config import ConfigError, LiveConfig, secret, websocket_proxy

from .bidi import Bidi, history_message, setup_message

HOST = "generativelanguage.googleapis.com"
ENDPOINT = f"wss://{HOST}/v1beta/interactions/live"
BIDI_ENDPOINT = f"wss://{HOST}/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"


class LiveError(RuntimeError):
    """只携带可打印、可记日志的故障原因。"""


class LiveBusy(LiveError):
    """服务端要求降低请求频率。"""

    def __init__(self, hint: str = "", *, signal: str = "quota"):
        # 服务端有时只说资源耗尽，不能据此推断是每分钟输入 token 达到了上限。
        self.signal = signal
        if re.search(r"tokens?[_ ]?per[_ ]?minute|\btpm\b", hint, re.I):
            self.signal = "tpm"
        elif re.search(r"requests?[_ ]?per[_ ]?day|\brpd\b", hint, re.I):
            self.signal = "rpd"
        # 只提取等待时长，不把可能含请求数据的服务端报错带进异常和日志。
        delay = 0.0
        if hint.isdigit() and len(hint) < 8:
            delay = float(hint)
        elif match := re.search(r"retry in\s+([\d.hms ]+)", hint, re.I):
            for value, unit in re.findall(r"(\d+(?:\.\d+)?)\s*([hms])", match[1].lower()):
                delay += float(value) * {"h": 3600, "m": 60, "s": 1}[unit]
        self.retry_after = math.ceil(min(delay, 86400)) if delay else 60
        reason = (
            "Live service busy"
            if self.signal in ("resource_exhausted", "try_again_later")
            else "Live rate limit exceeded"
        )
        super().__init__(f"{reason} (retry in {self.retry_after}s)")


def read_key(config: LiveConfig) -> str:
    name = config.api_key_env
    value = secret(name, required=False)
    if not value:
        path = os.getenv(name + "_FILE")
        if path is None and name == "GEMINI_API_KEY":
            path = "gemini-aistudio-apikey.txt"
        if path:
            try:
                value = Path(path).read_text(encoding="utf-8-sig")
            except (OSError, UnicodeError):
                raise ConfigError(f"cannot read Live API key file, set {name} or {name}_FILE") from None
    key = (value or "").strip()
    if not key or not key.isascii() or not key.isprintable() or " " in key or key.startswith(name + "="):
        raise ConfigError(f"missing or invalid Live API key, set {name} or {name}_FILE (raw key only)")
    return key


class GeminiSocket:
    """一次连接对应一次连续对话。鉴权只放请求头，关闭时释放连接池。"""

    def __init__(self, config: LiveConfig):
        try:
            import aiohttp
        except ImportError:
            raise ConfigError("Gemini Live requires aiohttp: pip install 'catman-io[live]'") from None
        self._aiohttp = aiohttp
        self._key = read_key(config)
        self.config = config
        self._session: Any = None
        self._ws: Any = None
        self._bidi: Bidi | None = None

    @property
    def connected(self) -> bool:
        return self._ws is not None and not self._ws.closed

    async def connect(self, instruction: str, tools: list[dict], *, history: str = "") -> None:
        if self._session is not None:
            await self.close(abort=True)

        # aiohttp 的 ws_connect 会跟随 HTTP 重定向，不能把自定义鉴权头发往重定向地址。
        async def reject_redirect(*_args: Any) -> None:
            raise LiveError("unexpected redirect during Live handshake")

        trace = self._aiohttp.TraceConfig()
        trace.on_request_redirect.append(reject_redirect)
        self._session = self._aiohttp.ClientSession(trace_configs=[trace])
        self._bidi = Bidi() if self.config.model == "gemini-4-live" else None
        try:
            self._ws = await self._session.ws_connect(
                BIDI_ENDPOINT if self._bidi else ENDPOINT,
                headers={"x-goog-api-key": self._key},
                proxy=websocket_proxy(HOST),
            )
        except self._aiohttp.ClientResponseError as exc:
            if exc.status == 429:
                raise LiveBusy((exc.headers or {}).get("Retry-After", ""), signal="http_429") from None
            raise LiveError(f"Live handshake failed (HTTP {exc.status})") from None
        if self._bidi:
            await self._ws.send_json(
                setup_message(self.config.model, instruction, tools, history=bool(history))
            )
        else:
            await self.send(
                "interaction.create",
                model=self.config.model,
                store=False,
                system_instruction=instruction,
                generation_config={"audio_config": {"vad_mode": "manual"}},
                tools=tools,
                **({"input": history, "input_mode": "silent"} if history else {}),
            )
        event = await self.receive()
        if event["event_type"] != "interaction.created":
            raise LiveError("Live did not accept session setup")
        if self._bidi and history:
            await self._ws.send_json(history_message(history))

    async def send(self, event: str, **kwargs: Any) -> None:
        if not self.connected:
            raise LiveError("Live socket closed")
        msg = self._bidi.encode(event, kwargs) if self._bidi else {"event_type": event, **kwargs}
        if msg is not None:
            await self._ws.send_json(msg)

    async def audio(self, pcm: bytes) -> None:
        await self.send("input.audio.append", data=base64.b64encode(pcm).decode("ascii"))

    async def receive(self) -> dict:
        while self.connected:
            if self._bidi and self._bidi.events:
                return self._bidi.events.popleft()
            if self._bidi and self._bidi.deadline is not None:
                remaining = self._bidi.deadline - time.monotonic()
                if remaining <= 0:
                    self._bidi.release_early_calls()
                    continue
                try:
                    msg = await self._ws.receive(timeout=remaining)
                except asyncio.TimeoutError:
                    self._bidi.release_early_calls()
                    continue
            else:
                msg = await self._ws.receive()
            if msg.type not in (self._aiohttp.WSMsgType.TEXT, self._aiohttp.WSMsgType.BINARY):
                if msg.type == self._aiohttp.WSMsgType.CLOSE:
                    hint = str(msg.extra or "")
                    if re.search(r"quota|rate.limit|too.many.requests|\b429\b", hint, re.I):
                        raise LiveBusy(hint)
                    if re.search(r"resource.{0,12}exhausted", hint, re.I):
                        raise LiveBusy(hint, signal="resource_exhausted")
                    if msg.data == 1013:
                        raise LiveBusy(hint, signal="try_again_later")
                    if re.search(
                        r"context.window|too many tokens|input token count|token limit|too long", hint, re.I
                    ):
                        raise LiveError(f"Live context limit (WebSocket {int(msg.data)})")
                    if re.search(r"too many function|number of (tools|function declarations)", hint, re.I):
                        raise LiveError(f"Live tool declaration limit (WebSocket {int(msg.data)})")
                    raise LiveError(f"Live socket closed (WebSocket {int(msg.data)})")
                break
            event = json.loads(msg.data)
            if self._bidi and "error" not in event:
                self._bidi.decode(event)
                continue
            kind = "error" if "error" in event else event["event_type"]
            if kind == "output.audio.append":
                continue
            if kind == "error":
                # 服务端错误消息可能回显请求字段。只记录简短的协议错误码。
                error = event.get("error") or {}
                code = str(error.get("code", "unknown")).lower()
                for detail in (code, str(error.get("status", "")).lower()):
                    if detail in (
                        "rate_limit_exceeded",
                        "resource_exhausted",
                        "429",
                        "quota_exceeded",
                        "too_many_requests",
                    ):
                        raise LiveBusy(str(error.get("message", "")), signal=detail)
                if code not in {
                    "invalid_argument",
                    "invalid_request_error",
                    "unauthenticated",
                    "permission_denied",
                    "not_found",
                    "internal",
                    "unavailable",
                }:
                    code = "unknown"
                raise LiveError(f"Live server error ({code})")
            if kind in ("interaction.failed", "interaction.cancelled", "interaction.completed"):
                raise LiveError("Live session ended unexpectedly")
            return event
        raise LiveError("Live connection lost")

    async def _complete(self) -> None:
        await self.send("interaction.complete")
        while self.connected:
            msg = await self._ws.receive()
            if msg.type not in (self._aiohttp.WSMsgType.TEXT, self._aiohttp.WSMsgType.BINARY):
                break
            if json.loads(msg.data).get("event_type") in ("interaction.completed", "error"):
                break

    async def close(self, *, abort: bool = False) -> None:
        try:
            if self.connected:
                try:
                    if self._bidi is None:
                        if abort:
                            await asyncio.wait_for(self.send("interaction.cancel"), 0.5)
                        else:
                            await asyncio.wait_for(self._complete(), 1.2)
                    await asyncio.wait_for(self._ws.close(), 0.6)
                except Exception:  # 断线或关闭超时仍要释放 session
                    pass
        finally:
            self._ws = None
            self._bidi = None
            if self._session is not None:
                await self._session.close()
                self._session = None
