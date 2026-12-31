"""容器内回环验收。多句共用同一连接，标准输出只写 WAV，计时写标准错误。"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
import wave

import aiohttp

from catman_io.audio.frames import SAMPLE_RATE
from catman_io.tts.pokka_model import LANGUAGE, MODEL, VOICE
from catman_io.tts.server import MAX_SAMPLES, TOKEN_ENV
from catman_io.voice_protocol import CHUNK_BYTES, read_token


async def synthesize(ws: aiohttp.ClientWebSocketResponse, index: int, text: str) -> bytes:
    request_id = str(index)
    begin = time.perf_counter()
    await ws.send_json({"op": "synthesize", "id": request_id, "text": text, "lang": LANGUAGE, "voice": VOICE})
    start = await ws.receive_json()
    if start != {
        "op": "start",
        "id": request_id,
        "model": MODEL,
        "voice": VOICE,
        "format": "s16le",
        "rate": SAMPLE_RATE,
        "channels": 1,
    }:
        raise ValueError("unexpected start")
    first = None
    pcm = bytearray()
    while True:
        msg = await ws.receive()
        if msg.type == aiohttp.WSMsgType.BINARY:
            if not msg.data or len(msg.data) % 2 or len(msg.data) > CHUNK_BYTES:
                raise ValueError("invalid PCM")
            if first is None:
                first = time.perf_counter() - begin
            pcm.extend(msg.data)
            if len(pcm) > MAX_SAMPLES * 2:
                raise ValueError("audio too long")
            continue
        if msg.type != aiohttp.WSMsgType.TEXT or msg.json() != {
            "op": "done",
            "id": request_id,
            "samples": len(pcm) // 2,
        }:
            raise ValueError("unexpected end")
        elapsed = time.perf_counter() - begin
        if first is None or not any(pcm):
            raise ValueError("empty audio")
        seconds = len(pcm) / (2 * SAMPLE_RATE)
        print(
            f"#{index} first={first * 1000:.0f}ms total={elapsed:.2f}s "
            f"audio={seconds:.2f}s RTF={elapsed / seconds:.3f}",
            file=sys.stderr,
        )
        return bytes(pcm)


async def run(texts: list[str], port: int) -> bytes:
    headers = {"Authorization": f"Bearer {read_token(TOKEN_ENV)}"}
    async with aiohttp.ClientSession(trust_env=False) as session:
        async with session.ws_connect(f"http://127.0.0.1:{port}/v1/tts", headers=headers) as ws:
            pcm = bytearray()
            for index, text in enumerate(texts, 1):
                pcm.extend(await asyncio.wait_for(synthesize(ws, index, text), timeout=90))
            return bytes(pcm)


def main() -> None:
    parser = argparse.ArgumentParser(description="Check Catman TTS and write a WAV to stdout")
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("texts", nargs="*", default=["要計幾耐呀？", "好，五分鐘後叫你。"])
    args = parser.parse_args()
    if sys.stdout.isatty():
        parser.error("redirect stdout to a WAV file")
    try:
        pcm = asyncio.run(run(args.texts, args.port))
    except Exception as exc:
        parser.error(f"TTS check failed ({type(exc).__name__})")
    with wave.open(sys.stdout.buffer, "wb") as output:
        output.setparams((1, 2, SAMPLE_RATE, 0, "NONE", ""))
        output.writeframes(pcm)


if __name__ == "__main__":
    main()
