"""独立 VPS 进程。单份 SenseVoice 模型，HTTP 整句识别和 WebSocket 增量上传共用推理线程。"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import hmac
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from aiohttp import WSCloseCode, WSMsgType, web

from catman_io.voice_protocol import MODEL_ID
from catman_io.voiceprint.protocol import MODEL as SPEAKER_MODEL
from catman_io.voiceprint.server import CampPlus, Extractor, SpeakerService

from . import SpeechRecognizer, Transcript
from .cpu import resolve_threads
from .protocol import (
    CHUNK_BYTES,
    HEARTBEAT_SECONDS,
    LANGUAGES,
    MAX_PREVIEWS,
    MAX_SAMPLES,
    MIN_SAMPLES,
    MODEL,
    read_token,
)

log = logging.getLogger(__name__)

_MODEL_HASHES = {
    "model.int8.onnx": "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51",
    "tokens.txt": "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc",
}


def verify_model(root: Path) -> None:
    """在加载前核实权重与词表，避免误用同文件名但不能区分普通话的粤语微调版。"""
    for name, expected in _MODEL_HASHES.items():
        digest = hashlib.sha256()
        with (root / name).open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"{name} checksum mismatch, expected {MODEL}")


def make_app(
    recognizer: SpeechRecognizer,
    token: str,
    *,
    max_clients: int = 4,
    model_id: str = MODEL,
    extractor: Extractor | None = None,
) -> web.Application:
    """入口负责加载、预热并指定模型标识。健康检查和每次识别都报告同一个标识。"""
    if not token or max_clients < 1:
        raise ValueError("token and a positive max_clients are required")
    if not MODEL_ID.fullmatch(model_id) or token in model_id:
        raise ValueError("invalid ASR model id")
    bearer = f"Bearer {token}".encode("ascii")
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="voice-asr")
    speaker = SpeakerService(extractor) if extractor is not None else None
    active = {"asr": 0, "speaker": 0}
    stopping = False
    sockets: set[web.WebSocketResponse] = set()

    async def shutdown(app: web.Application) -> None:
        # 部署替换时主动通知长连接，设备可立即重新发现实例。
        nonlocal stopping
        stopping = True
        await asyncio.gather(*(ws.close(code=WSCloseCode.GOING_AWAY) for ws in tuple(sockets)))

    async def cleanup(app: web.Application) -> None:
        pool.shutdown(wait=True, cancel_futures=True)

    async def recognize(pcm: bytes) -> dict:
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.int16, copy=False)
        # 数字静音也可能被模型转成一个标点，不能把这种输出交给语言判断和意图路由。
        tr = Transcript("", language="unknown")
        if audio.any():
            try:
                tr = await asyncio.get_running_loop().run_in_executor(pool, recognizer.transcribe, audio)
            except Exception as exc:
                log.error("inference failed: %s", type(exc).__name__)
                return {"error": "inference_failed"}
        text = tr.text if any(c.isalnum() for c in tr.text) else ""
        return {
            "op": "result",
            "model": model_id,
            "samples": len(audio),
            "language": tr.language if text and tr.language in LANGUAGES else "unknown",
            "text": text,
            "inference_ms": round(tr.elapsed * 1000, 1),
        }

    async def post(request: web.Request) -> web.Response:
        if request.content_type != "application/octet-stream" or "Content-Encoding" in request.headers:
            return web.json_response({"error": "expected_pcm"}, status=415)
        try:
            pcm = await asyncio.wait_for(request.read(), timeout=15)
        except web.HTTPRequestEntityTooLarge:
            return web.json_response({"error": "too_long"}, status=413)
        except asyncio.TimeoutError:
            return web.json_response({"error": "timeout"}, status=408)
        if len(pcm) > MAX_SAMPLES * 2:
            return web.json_response({"error": "too_long"}, status=413)
        if len(pcm) % 2 or len(pcm) < MIN_SAMPLES * 2:
            return web.json_response({"error": "invalid_pcm"}, status=400)
        result = await recognize(pcm)
        return web.json_response(result, status=500 if "error" in result else 200)

    async def exchange(ws: web.WebSocketResponse) -> None:
        pcm = bytearray()
        last = calls = 0
        while not ws.closed:
            # 保持读取，即使没有业务帧，aiohttp 也能处理心跳并回收失联连接。
            msg = await ws.receive()
            if msg.type == WSMsgType.BINARY:
                if not msg.data or len(msg.data) % 2 or len(msg.data) > CHUNK_BYTES:
                    await ws.send_json({"error": "invalid_pcm"})
                    break
                if len(pcm) + len(msg.data) > MAX_SAMPLES * 2:
                    await ws.send_json({"error": "too_long"})
                    break
                pcm.extend(msg.data)
                continue
            if msg.type != WSMsgType.TEXT:
                break
            try:
                command = json.loads(msg.data) if len(msg.data) < 256 else None
            except ValueError:
                command = None
            if command == {"op": "reset"}:
                pcm.clear()
                last = calls = 0
                await ws.send_json({"op": "ready"})
                continue
            samples = len(pcm) // 2
            if (
                not isinstance(command, dict)
                or command.get("op") != "recognize"
                or type(command.get("samples")) is not int
                or command["samples"] != samples
                or samples < MIN_SAMPLES
                or samples <= last
                or calls >= MAX_PREVIEWS + 1
            ):
                await ws.send_json({"error": "invalid_request"})
                break
            calls += 1
            last = samples
            # 等待时不再读该连接。后续帧由 WebSocket 流控，不能修改本次识别的快照。
            result = await recognize(bytes(pcm))
            await ws.send_json(result)
            if "error" in result:
                break

    async def stream(request: web.Request, service: str) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(
            compress=False, max_msg_size=CHUNK_BYTES + 1, timeout=1.0, heartbeat=HEARTBEAT_SECONDS
        )
        await ws.prepare(request)
        sockets.add(ws)
        try:
            if service == "speaker":
                assert speaker is not None
                await speaker.exchange(ws)
            else:
                await exchange(ws)
        except ConnectionError:
            pass  # 对端重新唤醒或取消，直接丢弃本次识别
        finally:
            sockets.discard(ws)
            # 较早版本的 aiohttp 会先唤醒 receive，两个关闭路径都应发送相同的停机码。
            await ws.close(code=WSCloseCode.GOING_AWAY if stopping else WSCloseCode.OK)
        return ws

    async def handle(request: web.Request) -> web.StreamResponse:
        if not hmac.compare_digest(request.headers.get("Authorization", "").encode(), bearer):
            return web.json_response({"error": "unauthorized"}, status=401)
        service = "speaker" if request.match_info.route.name == "speaker" else "asr"
        if active[service] >= max_clients:
            return web.json_response({"error": "busy"}, status=503)
        active[service] += 1
        try:
            return await (post(request) if request.method == "POST" else stream(request, service))
        except ConnectionError:
            # 客户端可能在写握手响应或读 HTTP 请求体时退出。不要把正常断连记作服务端异常。
            return web.json_response({"error": "disconnected"}, status=503)
        finally:
            active[service] -= 1

    async def health(request: web.Request) -> web.Response:
        result = {"status": "ok", "model": model_id}
        if speaker is not None:
            result["speaker"] = SPEAKER_MODEL
        return web.json_response(result)

    app = web.Application(client_max_size=MAX_SAMPLES * 2 + 1, handler_args={"auto_decompress": False})
    app.on_shutdown.append(shutdown)
    app.on_cleanup.append(cleanup)
    app.router.add_get("/healthz", health)
    app.router.add_get("/v1/asr", handle, allow_head=False)
    app.router.add_post("/v1/asr", handle)
    if speaker is not None:
        app.on_cleanup.append(speaker.cleanup)
        app.router.add_get("/v1/speaker", handle, name="speaker", allow_head=False)
    return app


def main() -> None:
    from .sherpa import SherpaRecognizer

    parser = argparse.ArgumentParser(description="Catman SenseVoice inference service")
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument(
        "--threads",
        default=os.getenv("ASR_THREADS") or "auto",
        metavar="auto|N",
        help="inference threads (default: ASR_THREADS or auto, one per available logical CPU)",
    )
    parser.add_argument("--max-clients", type=int, default=4)
    parser.add_argument("--speaker-model", type=Path, default=os.getenv("SPEAKER_MODEL") or None)
    args = parser.parse_args()
    if args.max_clients < 1:
        parser.error("max-clients must be positive")
    try:
        threads = resolve_threads(args.threads)
        token = read_token()
        verify_model(args.model_dir)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    logging.basicConfig(level=logging.INFO)
    log.info("SenseVoice inference threads=%d (requested=%s)", threads, args.threads)
    rec = SherpaRecognizer(args.model_dir, language="auto", threads=threads, use_itn=True)
    rec.warmup()
    extractor = None
    if args.speaker_model:
        try:
            extractor = CampPlus(args.speaker_model)
            log.info("speaker model ready: %s", SPEAKER_MODEL)
        except Exception as exc:
            log.error("speaker disabled: %s", type(exc).__name__)
    web.run_app(
        make_app(rec, token, max_clients=args.max_clients, extractor=extractor),
        host=args.host,
        port=args.port,
        access_log=None,
    )


if __name__ == "__main__":
    main()
