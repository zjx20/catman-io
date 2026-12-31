"""通过真实回环 WebSocket 测试 TTS 服务。无需 Pokka 权重、麦克风或网络。"""

import asyncio
import sys
import threading
from unittest.mock import Mock

import aiohttp
import pytest
from aiohttp.test_utils import TestClient, TestServer

from catman_io.tts import pokka, server

TOKEN = "loopback-tts-test-only"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
PATH = "/v1/tts"
PCM = b"\x12\x00" * 320


def request(key="a", **kwargs):
    return {"op": "synthesize", "id": key, "text": "要計幾耐呀？", **kwargs}


class Model:
    def __init__(self, packets=(PCM,)):
        self.packets = packets
        self.texts = []
        self.threads = []
        self.waiting = threading.Event()
        self.release = threading.Event()
        self.release.set()
        self.closed = threading.Event()

    def stream(self, text):
        self.texts.append(text)
        self.threads.append(threading.get_ident())
        try:
            for packet in self.packets:
                self.waiting.set()
                assert self.release.wait(5)
                if isinstance(packet, Exception):
                    raise packet
                yield packet
        finally:
            self.threads.append(threading.get_ident())
            self.closed.set()


def service(model, **kwargs):
    return TestClient(TestServer(server.make_app(model, TOKEN, **kwargs)))


async def start(ws, key="a", **kwargs):
    await ws.send_json(request(key, **kwargs))
    assert await ws.receive_json(timeout=2) == {
        "op": "start",
        "id": key,
        "model": "pokka-1.1-q8",
        "voice": "ko-f",
        "format": "s16le",
        "channels": 1,
        "rate": 16000,
    }


async def finish(ws, key, packets=(PCM,)):
    for expected in packets:
        assert await ws.receive_bytes(timeout=2) == expected
    assert await ws.receive_json(timeout=2) == {
        "id": key,
        "op": "done",
        "samples": sum(map(len, packets)) // 2,
    }


def test_auth_health_reuse_and_chunk_boundaries():
    async def run():
        full = b"\x01\x02" * (server.CHUNK_BYTES // 2)
        model = Model([full + PCM, PCM])
        async with service(model, max_clients=1) as client:
            for headers in ({}, {"Authorization": "Bearer wrong"}):
                with pytest.raises(aiohttp.WSServerHandshakeError) as err:
                    await client.ws_connect(PATH, headers=headers)
                assert err.value.status == 401
            async with client.ws_connect(PATH, headers=AUTH) as ws:
                assert (await client.get(PATH, headers=AUTH)).status == 503
                assert await (await client.get("/healthz")).json() == {
                    "status": "ok",
                    "lang": "yue",
                    "voice": "ko-f",
                    "model": "pokka-1.1-q8",
                }
                for key, text in [("a", "早晨。"), ("b", "晏晝好。")]:
                    await start(ws, key, text=text, lang="yue", voice="ko-f")
                    await finish(ws, key, (full, PCM, PCM))
                    # 已收到 done 的请求可能恰好也发出 cancel，不能干扰下一句。
                    await ws.send_json({"op": "cancel", "id": key})
            assert model.texts == ["早晨。", "晏晝好。"]
            assert len(set(model.threads)) == 1 and threading.get_ident() not in model.threads

    asyncio.run(run())


def test_busy_cancel_and_reuse_after_native_worker_exits():
    async def run():
        model = Model()
        model.release.clear()
        async with service(model) as client:
            async with (
                client.ws_connect(PATH, headers=AUTH, autoping=False) as ws,
                client.ws_connect(PATH, headers=AUTH) as other,
            ):
                try:
                    await start(ws)
                    assert await asyncio.to_thread(model.waiting.wait, 2)
                    await ws.send_json({"op": "cancel", "id": "a"})
                    # 等到 pong 说明服务端已处理前面的取消，即使模型还停在 next 里。
                    await ws.ping()
                    assert (await ws.receive(timeout=1)).type == aiohttp.WSMsgType.PONG
                    await other.send_json(request("busy"))
                    assert await other.receive_json(timeout=1) == {
                        "op": "error",
                        "id": "busy",
                        "code": "busy",
                    }
                    assert not model.closed.is_set()
                finally:
                    model.release.set()
                assert await ws.receive_json(timeout=2) == {"op": "cancelled", "id": "a"}
                assert model.closed.is_set()
                await start(ws, "b")
                await finish(ws, "b")
                assert len(model.texts) == 2 and len(set(model.threads)) == 1

    asyncio.run(run())


def test_cancel_after_audio_discards_late_packets():
    async def run():
        model = Model()

        def generate(text):
            try:
                yield PCM
                assert model.release.wait(5)
                yield b"\x01\x00"
            finally:
                model.closed.set()

        model.release.clear()
        model.stream = generate
        async with service(model) as client, client.ws_connect(PATH, headers=AUTH, autoping=False) as ws:
            try:
                await start(ws)
                assert await ws.receive_bytes(timeout=1) == PCM
                await ws.send_json({"op": "cancel", "id": "a"})
                await ws.ping()
                assert (await ws.receive(timeout=1)).type == aiohttp.WSMsgType.PONG
            finally:
                model.release.set()
            assert await ws.receive_json(timeout=2) == {"op": "cancelled", "id": "a"}
            assert model.closed.is_set()
            await start(ws, "b")
            await finish(ws, "b", [PCM, b"\x01\x00"])

    asyncio.run(run())


def test_rejects_invalid_parameters_without_inference():
    async def run():
        model = Model()
        async with service(model) as client, client.ws_connect(PATH, headers=AUTH) as ws:
            for i, fields in enumerate(
                [
                    {"text": "  "},
                    {"text": None},
                    {"text": "。。。"},
                    {"text": "a\ud800"},
                    {"voice": "zh"},
                    {"voice": "/tmp/voice"},
                    {"lang": "zh"},
                    {"extra": 1},
                    {"text": "好" * 301},
                ]
            ):
                await ws.send_json(request(str(i), **fields))
                code = "text_too_long" if i == 8 else "invalid_request"
                assert await ws.receive_json(timeout=1) == {"op": "error", "id": str(i), "code": code}
            assert not model.texts
            await start(ws, text="好" * 300)
            await finish(ws, "a")

    asyncio.run(run())


@pytest.mark.parametrize("overlap", [False, True])
def test_disconnect_or_overlap_closes_generator_and_releases_slot(overlap):
    async def run():
        model = Model()
        model.release.clear()
        async with service(model) as client:
            async with client.ws_connect(PATH, headers=AUTH) as ws:
                try:
                    await start(ws)
                    assert await asyncio.to_thread(model.waiting.wait, 1)
                    if overlap:
                        await ws.send_json(request("overlap"))
                        msg = await ws.receive(timeout=1)
                        assert msg.type == aiohttp.WSMsgType.CLOSE and msg.data == 1008
                    else:
                        await ws.close()
                finally:
                    model.release.set()
            assert await asyncio.to_thread(model.closed.wait, 1)
            async with client.ws_connect(PATH, headers=AUTH) as ws:
                await start(ws, "next")
                await finish(ws, "next")
        assert len(model.texts) == 2

    asyncio.run(run())


def test_backpressure_times_out_and_recovers(monkeypatch):
    async def run():
        model = Model()
        produced = []

        def generate(text):
            try:
                for i in range(5):
                    produced.append(i)
                    yield PCM
            finally:
                model.closed.set()

        async def stalled(ws, data):
            await asyncio.Event().wait()

        model.stream = generate
        async with service(model) as client:
            with monkeypatch.context() as m:
                m.setattr(server, "SEND_TIMEOUT", 0.05)
                m.setattr(server.web.WebSocketResponse, "send_bytes", stalled)
                async with client.ws_connect(PATH, headers=AUTH) as ws:
                    await start(ws)
                    assert (await ws.receive(timeout=2)).type == aiohttp.WSMsgType.CLOSE
                    assert model.closed.is_set() and produced == [0]
            async with client.ws_connect(PATH, headers=AUTH) as ws:
                await start(ws, "next")
                await finish(ws, "next", [PCM] * 5)

    asyncio.run(run())


@pytest.mark.parametrize("raw", ["{", "[]", '{"id":"bad id"}', '{"op":"cancel","id":"unknown"}', PCM])
def test_protocol_violation_closes_connection(raw):
    async def run():
        model = Model()
        async with service(model) as client, client.ws_connect(PATH, headers=AUTH) as ws:
            if isinstance(raw, bytes):
                await ws.send_bytes(raw)
            else:
                await ws.send_str(raw)
            msg = await ws.receive(timeout=1)
            assert msg.type == aiohttp.WSMsgType.CLOSE and msg.data == 1008
            assert not model.texts

    asyncio.run(run())


def test_limits_empty_and_failed_inference_are_terminal(monkeypatch, caplog):
    monkeypatch.setattr(server, "MAX_SAMPLES", len(PCM) // 2)

    async def run():
        model = Model()
        async with service(model) as client, client.ws_connect(PATH, headers=AUTH) as ws:
            for key, packets, code in [
                ("a", [], "empty_audio"),
                ("b", [b"\x01"], "inference_failed"),
                ("c", [PCM, RuntimeError(TOKEN + " private")], "inference_failed"),
                ("d", [PCM, PCM], "audio_too_long"),
            ]:
                model.packets = packets
                await start(ws, key, text="private")
                if len(packets) > 1:
                    assert await ws.receive_bytes(timeout=1) == PCM
                assert await ws.receive_json(timeout=1) == {"id": key, "op": "error", "code": code}
            model.packets = [PCM]
            await start(ws, "ok")
            await finish(ws, "ok")
            assert "private" not in caplog.text and TOKEN not in caplog.text

    asyncio.run(run())


def test_ping_pong_and_shutdown(monkeypatch):
    monkeypatch.setattr(server, "HEARTBEAT_SECONDS", 0.12)

    async def run():
        model = Model()
        app = server.make_app(model, TOKEN)
        async with TestClient(TestServer(app)) as client:
            async with client.ws_connect(PATH, headers=AUTH, autoping=False) as ws:
                for _ in range(2):
                    ping = await ws.receive(timeout=1)
                    assert ping.type == aiohttp.WSMsgType.PING and not model.texts
                    await ws.pong(ping.data)
                await start(ws)
                await finish(ws, "a")
                shutdown = asyncio.create_task(app.shutdown())
                msg = await ws.receive(timeout=1)
                assert msg.type == aiohttp.WSMsgType.CLOSE and msg.data == 1001
                await shutdown

    asyncio.run(run())


def test_cli_token_file_thread_override_and_warmup(monkeypatch, tmp_path):
    path = tmp_path / "key"
    path.write_text(TOKEN + "\n")
    monkeypatch.delenv(server.TOKEN_ENV, raising=False)
    monkeypatch.setenv(server.TOKEN_ENV + "_FILE", str(path))
    monkeypatch.setenv("TTS_THREADS", "4")
    monkeypatch.setattr(sys, "argv", ["tts", "--model-dir", str(tmp_path), "--threads", "2"])
    constructor = Mock()
    monkeypatch.setattr(pokka, "Pokka", constructor)
    monkeypatch.setattr(server, "make_app", Mock())
    monkeypatch.setattr(server.web, "run_app", Mock())
    server.main()
    constructor.assert_called_once_with(tmp_path, threads=2)
    constructor.return_value.warmup.assert_called_once()
    server.make_app.assert_called_once_with(constructor.return_value, TOKEN, max_clients=4)
