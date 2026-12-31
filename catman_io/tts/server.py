"""Pokka v1。每个 WebSocket 逐句合成，所有连接共用一个模型和一个推理线程。"""

from __future__ import annotations

import argparse
import asyncio
import hmac
import json
import logging
import os
import re
from collections.abc import Generator, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol

from aiohttp import WSCloseCode, WSMsgType, web

from catman_io.asr.cpu import resolve_threads
from catman_io.audio.frames import SAMPLE_RATE
from catman_io.voice_protocol import CHUNK_BYTES, HEARTBEAT_SECONDS, MODEL_ID, read_token

from .pokka_model import LANGUAGE, MODEL, VOICE
from .protocol import MAX_SAMPLES, MAX_TEXT, TOKEN_ENV

log = logging.getLogger(__name__)
SEND_TIMEOUT = 5.0
_ID = re.compile(r"[a-zA-Z0-9_.-]{1,64}")


class StreamingModel(Protocol):
    def stream(self, text: str) -> Iterator[bytes]:
        """逐块输出 16 kHz 单声道 s16le。"""


def _parse(raw: str) -> dict | None:
    try:
        command = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    if not isinstance(command, dict):
        return None
    request_id = command.get("id")
    if not isinstance(request_id, str) or not _ID.fullmatch(request_id):
        return None
    return command


def _validate(command: dict, lang: str, voice: str) -> str | None:
    if (
        command.get("op") != "synthesize"
        or command.keys() - {"op", "id", "text", "lang", "voice"}
        or command.get("lang", lang) != lang
        or command.get("voice", voice) != voice
    ):
        return "invalid_request"
    text = command.get("text")
    if not isinstance(text, str) or not any(c.isalnum() for c in text):
        return "invalid_request"
    if not all(c.isprintable() or c.isspace() for c in text):
        return "invalid_request"
    if len(text) > MAX_TEXT:
        return "text_too_long"
    return None


def _packets(model: StreamingModel, text: str) -> Generator[bytes, None, None]:
    # 延迟到第一次 next 才创建原生流。提前 close 时 yield from 也会关闭内层生成器。
    yield from model.stream(text)


async def _transfer(
    ws: web.WebSocketResponse,
    pool: ThreadPoolExecutor,
    model: StreamingModel,
    text: str,
    cancelled: asyncio.Event,
) -> dict:
    loop = asyncio.get_running_loop()
    packets = _packets(model, text)
    samples = 0
    try:
        while not cancelled.is_set() and not ws.closed:
            # 写完一包再拉下一包。慢连接不会让推理结果堆在无界队列里。
            packet = await loop.run_in_executor(pool, next, packets, None)
            if packet is None:
                if not samples:
                    return {"op": "error", "code": "empty_audio"}
                return {"op": "done", "samples": samples}
            if not isinstance(packet, bytes) or not packet or len(packet) % 2:
                raise ValueError("invalid PCM packet")
            samples += len(packet) // 2
            if samples > MAX_SAMPLES:
                return {"op": "error", "code": "audio_too_long"}
            for offset in range(0, len(packet), CHUNK_BYTES):
                if cancelled.is_set() or ws.closed:
                    return {"op": "cancelled"}
                await asyncio.wait_for(ws.send_bytes(packet[offset : offset + CHUNK_BYTES]), SEND_TIMEOUT)
        return {"op": "cancelled"}
    finally:
        # 不从事件循环线程关闭正在执行 next 的原生迭代器。退出前一直占用推理名额。
        await loop.run_in_executor(pool, packets.close)


def make_app(
    model: StreamingModel,
    token: str,
    *,
    max_clients: int = 4,
    model_id: str = MODEL,
    lang: str = LANGUAGE,
    voice: str = VOICE,
) -> web.Application:
    """入口绑定一个已预热的合成器及默认音色。请求只能使用该音色，不能指定底层文件。"""
    if not token or max_clients < 1:
        raise ValueError("token and a positive max_clients are required")
    if any(not MODEL_ID.fullmatch(value) or token in value for value in (model_id, lang, voice)):
        raise ValueError("invalid TTS model, language or voice id")
    bearer = f"Bearer {token}".encode("ascii")
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="voice-tts")
    sockets: set[web.WebSocketResponse] = set()
    clients = 0
    busy = stopping = False

    async def speak(ws: web.WebSocketResponse, command: dict, cancelled: asyncio.Event) -> None:
        nonlocal busy
        request_id = command["id"]
        try:
            await ws.send_json(
                {
                    "op": "start",
                    "id": request_id,
                    "model": model_id,
                    "voice": voice,
                    "rate": SAMPLE_RATE,
                    "format": "s16le",
                    "channels": 1,
                }
            )
            try:
                result = await _transfer(ws, pool, model, command["text"].strip(), cancelled)
            except (ConnectionError, asyncio.TimeoutError):
                raise
            except Exception as exc:
                # 原生错误可能包含请求原文，日志和协议均只返回类别。
                log.error("TTS inference failed: %s", type(exc).__name__)
                result = {"op": "error", "code": "inference_failed"}
            if not ws.closed:
                if cancelled.is_set():
                    result = {"op": "cancelled"}
                await ws.send_json({"id": request_id, **result})
        except (ConnectionError, asyncio.TimeoutError):
            # 超时后不能再等待慢客户端排空发送缓冲。
            await ws.close(drain=False)
        finally:
            busy = False

    async def exchange(ws: web.WebSocketResponse) -> None:
        nonlocal busy
        task: asyncio.Task | None = None
        last_id = None
        cancelled = asyncio.Event()
        try:
            async for msg in ws:
                command = _parse(msg.data) if msg.type == WSMsgType.TEXT else None
                if command is None:
                    break
                request_id = command["id"]
                if command == {"op": "cancel", "id": last_id}:
                    # 终态可能已在路上。忽略重复或迟到的取消，不能再回第二个终态。
                    cancelled.set()
                    continue
                if task is not None and not task.done():
                    break  # 音频帧不带 ID，禁止同一连接上交叠请求
                if request_id == last_id or command.get("op") == "cancel":
                    break
                last_id = request_id
                error = _validate(command, lang, voice)
                if error or busy:
                    await ws.send_json({"op": "error", "id": request_id, "code": error or "busy"})
                    continue
                busy = True
                cancelled = asyncio.Event()
                task = asyncio.create_task(speak(ws, command, cancelled))
            else:
                # 正常关闭（包括旧版 aiohttp 提前结束接收）由 handle 统一发关闭码。
                return
            if not ws.closed:
                cancelled.set()
                await ws.close(code=WSCloseCode.POLICY_VIOLATION)
        finally:
            cancelled.set()
            if task is not None:
                await task

    async def handle(request: web.Request) -> web.StreamResponse:
        nonlocal clients
        if not hmac.compare_digest(request.headers.get("Authorization", "").encode(), bearer):
            return web.json_response({"error": "unauthorized"}, status=401)
        if stopping or clients >= max_clients:
            return web.json_response({"error": "busy"}, status=503)
        ws = web.WebSocketResponse(
            compress=False, max_msg_size=8192, timeout=1.0, heartbeat=HEARTBEAT_SECONDS
        )
        clients += 1
        try:
            await ws.prepare(request)
            sockets.add(ws)
            await exchange(ws)
        except ConnectionError:
            if not ws.prepared:
                return web.json_response({"error": "disconnected"}, status=503)
        finally:
            clients -= 1
            sockets.discard(ws)
            if ws.prepared:
                await ws.close(code=WSCloseCode.GOING_AWAY if stopping else WSCloseCode.OK)
        return ws

    async def health(request: web.Request) -> web.Response:
        return web.json_response({"status": "ok", "model": model_id, "lang": lang, "voice": voice})

    async def shutdown(app: web.Application) -> None:
        nonlocal stopping
        stopping = True
        await asyncio.gather(*(ws.close(code=WSCloseCode.GOING_AWAY) for ws in tuple(sockets)))

    async def cleanup(app: web.Application) -> None:
        await asyncio.to_thread(pool.shutdown, wait=True, cancel_futures=True)

    app = web.Application(handler_args={"auto_decompress": False})
    app.on_shutdown.append(shutdown)
    app.on_cleanup.append(cleanup)
    app.router.add_get("/healthz", health)
    app.router.add_get("/v1/tts", handle, allow_head=False)
    return app


def main() -> None:
    from .pokka import Pokka

    parser = argparse.ArgumentParser(description="Catman Pokka inference service")
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("--threads", default=os.getenv("TTS_THREADS") or "2", metavar="auto|N")
    parser.add_argument("--max-clients", type=int, default=4)
    args = parser.parse_args()
    if args.max_clients < 1:
        parser.error("max-clients must be positive")
    try:
        threads = resolve_threads(args.threads, env="TTS_THREADS")
        token = read_token(TOKEN_ENV)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    logging.basicConfig(level=logging.INFO)
    log.info("Pokka inference threads=%d (requested=%s)", threads, args.threads)
    try:
        model = Pokka(args.model_dir, threads=threads)
        model.warmup()
    except ImportError:
        parser.error("missing Pokka dependencies, install deploy/pokka/requirements.txt with Python 3.13")
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(f"Pokka initialization failed: {exc}")
    web.run_app(
        make_app(model, token, max_clients=args.max_clients),
        host=args.host,
        port=args.port,
        access_log=None,
    )


if __name__ == "__main__":
    main()
