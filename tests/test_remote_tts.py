"""用真实回环 WebSocket 检查语音分包、取消、故障和播放。"""

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from unittest.mock import AsyncMock

import numpy as np
import pytest
from aiohttp import WSMsgType, web

from catman_io import voice_transport
from catman_io.asr import Transcript
from catman_io.config import Config, ConfigError
from catman_io.dialog import ReplyDone, ReplyStarted, Turn, TurnFailed
from catman_io.pipeline import VoicePipeline
from catman_io.tts import StreamingSynthesizer, create_synthesizer
from catman_io.tts.protocol import MAX_SAMPLES, TOKEN_ENV
from catman_io.tts.remote import RemoteTTS
from catman_io.tts.speaker import ListOutput, Speaker
from catman_io.voice import RemoteError, RemoteUnavailable
from tests.test_asr_server import TOKEN
from tests.test_pipeline import CountingResponder
from tests.test_remote_asr import Detector, service, until
from tests.test_remote_connection import instrument
from tests.test_tts_server import Model
from tests.test_tts_server import server as tts_server

PCM = np.full(1600, 1250, dtype="<i2")
TEXT = "今朝食咗早餐未？"


@pytest.fixture(autouse=True)
def token(monkeypatch):
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    monkeypatch.setattr(voice_transport, "_backoff", lambda n: 0.03)


@contextmanager
def provider(handler):
    app = web.Application()
    app.router.add_get("/v1/tts", handler)
    with service(app) as cfg:
        cfg.asr.backend, cfg.tts.backend = "none", "remote"
        cfg.tts.remote.url = cfg.asr.remote.url.replace("/v1/asr", "/v1/tts")
        yield cfg


@contextmanager
def client(script, *, fallback=False):
    requests = []

    async def serve(req):
        ws = web.WebSocketResponse()
        await ws.prepare(req)
        requests.append(req.headers.get("Authorization") == f"Bearer {TOKEN}")
        async for frame in ws:
            msg = frame.json()
            await script(ws, msg)
        return ws

    with provider(serve) as cfg:
        cfg.tts.remote.fallback_to_edge = fallback
        edge = AsyncMock() if fallback else None
        if edge:
            edge.synthesize_async.return_value = PCM
        tts = RemoteTTS(cfg.tts, fallback=edge)
        try:
            tts.start()
            yield tts, requests
        finally:
            tts.close()
            assert tts.transport.loop.is_closed() and not tts.transport._thread.is_alive()


async def start(ws, key, **fields):
    await ws.send_json(
        {
            "op": "start",
            "model": "synth-v1",
            "voice": "ko-f",
            "rate": 16000,
            "channels": 1,
            "format": "s16le",
            "id": key,
            **fields,
        }
    )


async def done(ws, key, samples=len(PCM)):
    await ws.send_json({"op": "done", "id": key, "samples": samples})


@pytest.mark.parametrize(
    ("ms", "sizes"),
    [(0, [490, 310, 800, 20]), (50, [800, 800, 20]), (100, [1600, 20]), (200, [1620])],
)
def test_startup_buffer_only_gates_the_first_callback(ms, sizes):
    async def script(ws, msg):
        assert "startup_buffer_ms" not in msg
        await start(ws, msg["id"])
        for n in (490, 310, 800, 20):
            await ws.send_bytes(PCM[:n].tobytes())
        await done(ws, msg["id"], 1620)

    with client(script) as (tts, _):
        assert tts.cfg.remote.startup_buffer_ms == 100
        tts.cfg.remote.startup_buffer_ms = ms
        for _ in range(2):
            played = []
            audio = tts.synthesize(TEXT, on_audio=played.append)
            assert [len(part) for part in played] == sizes
            np.testing.assert_array_equal(np.concatenate(played), audio)


def test_immediate_playback_prevents_edge_after_partial_audio():
    async def script(ws, msg):
        await start(ws, msg["id"])
        await ws.send_bytes(PCM[:490].tobytes())
        await ws.send_json({"op": "error", "id": msg["id"], "code": "inference_failed"})

    with client(script, fallback=True) as (tts, _):
        tts.cfg.remote.startup_buffer_ms = 0
        played = []
        with pytest.raises(RemoteUnavailable):
            tts.synthesize(TEXT, on_audio=played.append)
        assert [len(part) for part in played] == [490]
        tts.fallback.synthesize_async.assert_not_awaited()


def test_remote_tts_startup_buffer_config(tmp_path):
    path = tmp_path / "config.yaml"
    for value in ("0", "50", "100", "-1", "false", "1.5", "60001"):
        path.write_text(f"tts:\n  remote:\n    startup_buffer_ms: {value}\n")
        if value in ("0", "50", "100"):
            assert Config.load(path).tts.remote.startup_buffer_ms == int(value)
        else:
            with pytest.raises(ConfigError, match="startup_buffer_ms"):
                Config.load(path)


def test_streams_before_done_and_serializes_short_followup_without_edge_deps(monkeypatch):
    release = threading.Event()
    played = []
    cmds = []

    async def script(ws, msg):
        cmds.append(msg)
        key = msg["id"]
        await start(ws, key)
        if len(cmds) == 1:
            await ws.send_bytes(PCM[:800].tobytes())
            await ws.send_bytes(PCM[800:].tobytes())
            await asyncio.to_thread(release.wait, 2)
            await ws.send_bytes(PCM[:50].tobytes())
            await done(ws, key, len(PCM) + 50)
        else:
            await ws.send_bytes(PCM[:50].tobytes())
            await done(ws, key, 50)

    async def run(tts):
        first = asyncio.create_task(tts.synthesize_async(TEXT, on_audio=played.append))
        try:
            await asyncio.to_thread(until, lambda: played)
            assert not first.done()
            second = asyncio.create_task(tts.synthesize_async("早晨。", on_audio=played.append))
            await asyncio.sleep(0.03)
            assert len(cmds) == 1 and [len(c) for c in played] == [1600]
        finally:
            release.set()
        one, two = await asyncio.gather(first, second)
        assert len(one) == 1650 and len(two) == 50
        np.testing.assert_array_equal(np.concatenate(played), np.concatenate([one, two]))

    monkeypatch.setattr("catman_io.tts.find_spec", lambda name: None)
    with client(script) as (tts, calls):
        assert isinstance(tts, StreamingSynthesizer)
        tts.cfg.remote.voice = "ko-f"
        asyncio.run(run(tts))
        assert calls == [True]
    assert cmds[0] == {"op": "synthesize", "text": TEXT, "lang": "yue", "voice": "ko-f", "id": "r1"}
    assert cmds[1]["id"] != cmds[0]["id"]


@pytest.mark.parametrize(
    "bad",
    [
        "wrong_id",
        "voice",
        "format",
        "rate",
        "channels",
        "missing_start",
        "repeated_start",
        "no_packets",
        "odd",
        "empty",
        "too_long",
        "count",
        "json",
        "echo",
        "unknown_error",
        "rejected",
    ],
)
def test_bad_response_does_not_relay_or_disclose(bad, caplog):
    async def script(ws, msg):
        key = msg["id"]
        if bad == "json":
            return await ws.send_str(TOKEN)
        if bad in ("unknown_error", "rejected"):
            code = "invalid_request" if bad == "rejected" else TOKEN
            return await ws.send_json({"op": "error", "id": key, "code": code})
        fields = {
            "wrong_id": {"id": "r2"},
            "voice": {"voice": "other"},
            "format": {"format": "wav"},
            "rate": {"rate": 24000},
            "channels": {"channels": True},
            "echo": {"model": TOKEN},
        }
        if bad != "missing_start":
            await start(ws, key, **fields.get(bad, {}))
        if bad in fields:
            return
        if bad == "repeated_start":
            return await start(ws, key)
        if bad == "too_long":
            for _ in range(MAX_SAMPLES // len(PCM) + 1):
                await ws.send_bytes(PCM.tobytes())
            return
        if bad == "no_packets":
            return await done(ws, key, 0)
        await ws.send_bytes({"odd": b"1", "empty": b""}.get(bad, PCM[:1].tobytes()))
        if bad == "count":
            await done(ws, key, 123)

    with client(script, fallback=True) as (tts, _):
        tts.cfg.remote.voice = "ko-f"
        with pytest.raises(RemoteError) as error:
            tts.synthesize(TEXT)
        assert not isinstance(error.value, RemoteUnavailable)
        assert TOKEN not in str(error.value) + caplog.text and TEXT not in caplog.text
        tts.fallback.synthesize_async.assert_not_awaited()


@pytest.mark.parametrize("terminal", ["cancelled", "done", "missing"])
def test_cancel_drains_old_packets_and_reuses_only_after_terminal(terminal, monkeypatch):
    monkeypatch.setattr("catman_io.tts.remote._CANCEL_TIMEOUT", 0.12)
    sent, cancelled = threading.Event(), threading.Event()
    old, new = [], []

    async def script(ws, msg):
        key = msg["id"]
        if msg["op"] == "cancel":
            assert key == "r1"
            cancelled.set()
            await ws.send_bytes(PCM.tobytes())
            if terminal == "cancelled":
                await ws.send_json({"op": "cancelled", "id": key})
            elif terminal == "done":
                await done(ws, key, 2 * len(PCM))
        else:
            await start(ws, key)
            if key == "r1":
                await ws.send_bytes(PCM.tobytes())
                sent.set()
            else:
                await ws.send_bytes((-PCM).tobytes())
                await done(ws, key)

    async def run(tts):
        task = asyncio.create_task(tts.synthesize_async(TEXT, on_audio=old.append))
        await asyncio.to_thread(until, lambda: sent.is_set() and old)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await tts.synthesize_async("下一句", on_audio=new.append)

    with client(script, fallback=True) as (tts, requests):
        asyncio.run(run(tts))
        assert cancelled.is_set() and len(requests) == (2 if terminal == "missing" else 1)
        tts.fallback.synthesize_async.assert_not_awaited()
    np.testing.assert_array_equal(np.concatenate(old), PCM)
    np.testing.assert_array_equal(np.concatenate(new), -PCM)


@pytest.mark.parametrize("failure", ["first_timeout", "busy", "before", "after", "gap_timeout"])
def test_edge_only_before_playback(failure):
    output = []

    async def script(ws, msg):
        key = msg["id"]
        if msg["op"] == "cancel":
            return await ws.send_json({"op": "cancelled", "id": key})
        if failure == "busy":
            return await ws.send_json({"op": "error", "code": "busy", "id": key})
        await start(ws, key)
        if failure == "first_timeout":
            return
        await ws.send_bytes(PCM[:5].tobytes() if failure == "before" else PCM.tobytes())
        if failure != "gap_timeout":
            await ws.close()

    with client(script, fallback=True) as (tts, _):
        tts.cfg.remote.first_audio_timeout = tts.cfg.remote.packet_timeout = 0.15
        if failure in ("after", "gap_timeout"):
            with pytest.raises(RemoteUnavailable):
                tts.synthesize(TEXT, on_audio=output.append)
            assert len(output) == 1
            tts.fallback.synthesize_async.assert_not_awaited()
        else:
            np.testing.assert_array_equal(tts.synthesize(TEXT, on_audio=output.append), PCM)
            assert not output
            tts.fallback.synthesize_async.assert_awaited_once_with(TEXT, cache=False, on_audio=output.append)


def test_idle_heartbeat_and_reconnect_without_audio(monkeypatch):
    calls, frames = [], []
    monkeypatch.setattr(voice_transport, "HEARTBEAT_SECONDS", 0.12)

    async def peer(req):
        ws = web.WebSocketResponse(autoping=False)
        await ws.prepare(req)
        calls.append(req.path)
        await ws.ping(b"server")
        async for msg in ws:
            frames.append(msg.type)
            if msg.type == WSMsgType.PING and frames.count(WSMsgType.PING) < 3:
                await ws.pong(msg.data)
        return ws

    with provider(peer) as cfg:
        tts = create_synthesizer(cfg)
        tts.start()
        try:
            until(lambda: len(calls) == 2)
            assert frames[0] == WSMsgType.PONG
            assert frames.count(WSMsgType.PING) == 3
            assert not set(frames) - {WSMsgType.PING, WSMsgType.PONG}
        finally:
            tts.close()


@pytest.mark.parametrize("url", ["http://host/x", "https://u@host/", "https://host/x?", "https://x/#"])
def test_static_control_rejects_unsafe_urls(url):
    from catman_io.config import Config

    cfg = Config()
    cfg.tts.backend, cfg.tts.remote.url = "remote", url
    with pytest.raises(ConfigError, match="tts.remote.url"):
        create_synthesizer(cfg)


@pytest.mark.parametrize("status", [401, 403, 307, 503])
def test_handshake_status_controls_edge_and_redirects(status, caplog):
    reached = []

    async def peer(req):
        reached.append(req.path)
        return web.Response(status=status, text=TOKEN, headers={"Location": target})

    with provider(peer) as dest, provider(peer) as cfg:
        target = dest.tts.remote.url
        cfg.tts.remote.fallback_to_edge = True
        fallback = AsyncMock()
        fallback.synthesize_async.return_value = PCM
        tts = RemoteTTS(cfg.tts, fallback=fallback)
        try:
            if status == 503:
                np.testing.assert_array_equal(tts.synthesize(TEXT), PCM)
                fallback.synthesize_async.assert_awaited_once()
            else:
                with pytest.raises(RemoteError) as err:
                    tts.synthesize(TEXT)
                assert not isinstance(err.value, RemoteUnavailable)
                fallback.synthesize_async.assert_not_awaited()
                assert len(reached) == 1
            assert TOKEN not in caplog.text
        finally:
            tts.close()


@pytest.mark.parametrize("kind", ["rule", "alarm", "live", "interrupted"])
def test_pipeline_streaming_and_stop(kind, monkeypatch):
    model = Model([PCM.tobytes(), PCM.tobytes()])
    app = tts_server.make_app(model, TOKEN)
    calls = instrument(app)
    if kind == "interrupted":
        model.release.clear()
    monkeypatch.setattr("catman_io.tts.find_spec", lambda name: None)  # 远程模式可不装 Edge
    with service(app) as cfg:
        cfg.tts.backend = "remote"
        cfg.tts.remote.url = cfg.asr.remote.url.replace("/v1/asr", "/v1/tts")
        cfg.asr.backend = "none"
        output = ListOutput()
        responder = CountingResponder()
        tts = create_synthesizer(cfg)
        turn = Turn("one", 1, kind="alarm" if kind == "alarm" else "voice")
        speaker = Speaker(output, volume=1)
        speaker.set_gen(turn.gen)
        pipe = VoicePipeline(
            cfg, frames=[], detector=Detector(), vad=None, speaker=speaker, responder=responder, tts=tts
        )
        try:
            if kind == "live":
                asyncio.run(pipe._speak_live(turn, TEXT, False))
                assert turn.info["live_audio_started"] and turn.info["reply_text"] == TEXT
            elif kind == "alarm":
                pipe._do_deliver(turn)
            elif kind == "rule":
                pipe._respond(turn, lambda say: responder.respond(turn, Transcript("而家幾點"), say))
            else:
                from catman_io.dialog import Cancel

                with ThreadPoolExecutor(max_workers=1) as pool:
                    job = pool.submit(pipe._speak_for(turn), TEXT)
                    try:
                        assert model.waiting.wait(2)
                        pipe._execute(Cancel(turn), 0.2)
                        assert not job.result(timeout=0.4)
                        assert turn.cancelled.is_set() and not output.audio.size
                    finally:
                        model.release.set()
                    speaker.set_gen(2)
                    assert pipe._speak_for(Turn("two", 2))("下一句。")
            assert speaker.wait(timeout=1)
            np.testing.assert_array_equal(output.audio, np.tile(PCM, 2))
            assert isinstance(pipe.events.get_nowait(), ReplyStarted)
            if kind in ("rule", "alarm"):
                assert isinstance(pipe.events.get_nowait(), ReplyDone)
            assert not pipe.events.qsize() and calls == [("GET", "/v1/tts", True)]
        finally:
            model.release.set()
            tts.close()
            speaker.close()


def test_pipeline_does_not_repeat_action_or_speech_when_tts_is_offline():
    async def offline(req):
        return web.Response(status=503)

    with provider(offline) as cfg:
        tts = create_synthesizer(cfg)
        output = ListOutput()
        responder = CountingResponder()
        speaker = Speaker(output)
        turn = Turn("a", 1)
        speaker.set_gen(1)
        pipe = VoicePipeline(
            cfg, frames=[], detector=Detector(), vad=None, speaker=speaker, responder=responder, tts=tts
        )
        try:
            pipe._do_deliver(turn)
            assert isinstance(pipe.events.get_nowait(), TurnFailed)
            assert turn.info["tts_failed"] and "503" in turn.info["error"]
            assert not output.audio.size
        finally:
            tts.close()
            speaker.close()


def test_total_timeout_during_cancel_handshake_never_reuses_old_socket():
    cancelled = threading.Event()

    async def script(ws, msg):
        key = msg["id"]
        if msg["op"] == "cancel":
            cancelled.set()
            return  # 旧服务器卡住，终态迟迟不返回
        await start(ws, key)
        if key != "r1":
            await ws.send_bytes(PCM.tobytes())
            await done(ws, key)

    with client(script) as (tts, requests):
        tts.cfg.timeout = 0.25
        tts.cfg.remote.first_audio_timeout = 0.1
        with pytest.raises(RemoteUnavailable, match="timeout"):
            tts.synthesize(TEXT)
        assert cancelled.wait(1)
        until(lambda: len(requests) == 2)
        np.testing.assert_array_equal(tts.synthesize("下一句。"), PCM)


def test_full_64_kib_frame_and_simultaneous_cold_start():
    from catman_io.voice_protocol import CHUNK_BYTES

    audio = np.arange(CHUNK_BYTES // 2, dtype="<i2")
    model = Model([audio.tobytes()])
    app = tts_server.make_app(model, TOKEN)
    calls = instrument(app)
    with service(app) as cfg:
        cfg.tts.backend = "remote"
        cfg.tts.remote.url = cfg.asr.remote.url.replace("/v1/asr", "/v1/tts")
        tts = create_synthesizer(cfg)
        try:
            with ThreadPoolExecutor(max_workers=3) as pool:
                futures = [pool.submit(tts.synthesize, text) for text in ("早晨", "午安", "晚安")]
                for future in futures:
                    np.testing.assert_array_equal(future.result(timeout=3), audio)
            assert len(calls) == 1 and sorted(model.texts) == sorted(["早晨", "午安", "晚安"])
        finally:
            tts.close()
