"""固定入口由外部提供。用真实回环 HTTP、WebSocket 和独立服务实例验证发现与长连接。"""

import asyncio
import logging
import threading
import time
from contextlib import ExitStack, contextmanager

import aiohttp
import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from catman_io import voice_transport as remote_transport
from catman_io.asr.protocol import CHUNK_BYTES, MIN_SAMPLES, MODEL, TOKEN_ENV
from catman_io.asr.remote import RemoteError, RemoteRecognizer, RemoteUnavailable
from catman_io.asr.server import make_app
from catman_io.config import ConfigError, RemoteAsrConfig
from catman_io.pipeline import VoicePipeline
from catman_io.tts.speaker import ListOutput, Speaker
from tests.test_asr_server import AUTH, TOKEN, Model
from tests.test_pipeline import CountingResponder
from tests.test_remote_asr import Detector, service, until

PCM = np.arange(MIN_SAMPLES, dtype=np.int16)


def result(samples, text="直連"):
    return dict(op="result", text=text, model=MODEL, samples=samples, language="yue", inference_ms=1)


class Gateway:
    """模拟已部署的发现接口和固定入口的 HTTP 代理。记录是否通过鉴权，不记录请求头。"""

    def __init__(self):
        self.app = web.Application()
        self.app.router.add_get("/asr/endpoint", self.discover)
        self.app.router.add_post("/asr/v1/asr", self.recognize)
        self.app.router.add_post("/explicit", self.recognize)
        self.url = ""
        self.calls = []
        self.posts = []
        self.status = self.post_status = 200
        self.override = {}
        self.response = None

    async def discover(self, request):
        authorized = request.headers.get("Authorization") == AUTH["Authorization"]
        self.calls.append(authorized)
        if not authorized:
            return web.Response(status=401, text="private credentials")
        if self.response is not None:
            return self.response()
        body = {"status": "ok", "model": MODEL, "url": self.url, **self.override}
        return web.json_response(body, status=self.status, headers={"Cache-Control": "no-store"})

    async def recognize(self, request):
        if request.headers.get("Authorization") != AUTH["Authorization"]:
            return web.Response(status=401)
        pcm = await request.read()
        self.posts.append((request.path, pcm))
        return web.json_response(result(len(pcm) // 2, "固定入口"), status=self.post_status)


@contextmanager
def gateway():
    gw = Gateway()
    with service(gw.app) as cfg:
        cfg.asr.remote.discovery_url = cfg.asr.remote.url.replace("/v1/asr", "/asr/endpoint")
        cfg.asr.remote.url = ""  # 禁止从静态配置猜测实例地址
        yield gw, cfg


@pytest.fixture(autouse=True)
def token(monkeypatch):
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    monkeypatch.delenv(TOKEN_ENV + "_FILE", raising=False)


def instrument(app):
    calls = []

    @web.middleware
    async def trace(request, handler):
        calls.append(
            (request.method, request.path, request.headers.get("Authorization") == AUTH["Authorization"])
        )
        return await handler(request)

    app.middlewares.append(trace)
    return calls


def test_pipeline_connects_before_first_frame_and_rediscovers_on_shutdown(monkeypatch):
    # 即使系统把所有流量送往坏代理，发现、握手、HTTP 都应直连。
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "")
    monkeypatch.setenv("no_proxy", "")
    model1, model2 = Model(), Model()
    one, two = make_app(model1, TOKEN), make_app(model2, TOKEN)
    first, second = instrument(one), instrument(two)
    with gateway() as (gw, cfg), service(two) as new, ExitStack() as old_instance:
        gw.url = old_instance.enter_context(service(one)).asr.remote.url
        rec = RemoteRecognizer(cfg.asr.remote)

        def frames():
            # 第一轮发现由设备启动触发，在给流水线任何音频之前等待握手。
            until(lambda: len(first) == 1)
            assert gw.calls == [True] and not model1.audio
            assert rec.seal(PCM).result().text == "句子1"
            rec.cancel()  # 正常回合结束也会调用 cancel，不能拆掉已交付结果的连接
            assert rec.seal(PCM + 10).result().text == "句子2"
            assert rec.transcribe(PCM + 20).text == "句子3"
            assert first == [("GET", "/v1/asr", True), ("POST", "/v1/asr", True)]
            assert gw.calls == [True] and not gw.posts
            gw.url = new.asr.remote.url
            old_instance.close()
            # 旧实例停服，保持设备空闲。后台应自行重新发现不同端口的实例。
            until(lambda: len(second) == 1)
            assert not model2.audio
            assert rec.seal(PCM + 30).result().text == "句子1"
            assert np.array_equal(model2.audio[0], PCM + 30)
            assert second == [("GET", "/v1/asr", True)] and gw.calls == [True, True]
            yield np.zeros_like(PCM)

        pipe = VoicePipeline(
            cfg,
            frames=frames(),
            detector=Detector(),
            vad=None,
            speaker=Speaker(ListOutput()),
            responder=CountingResponder(),
            asr=rec,
        )
        pipe.run()
        assert rec.transport.loop.is_closed() and not rec.transport._thread.is_alive()
        rec.close()


def test_listen_keeps_recording_while_waiting_for_asr(monkeypatch, tmp_path, capsys):
    from catman_io import cli

    model = Model()
    model.release.clear()
    app = make_app(model, TOKEN)
    calls = instrument(app)

    class Wake(Detector):
        names = ["test"]

        def process_with_vad(self, frame, vad, *, gate_threshold):
            return ([object()] if frame[0] == -1 else []), float(frame[0] > 0)

    class Recordings:
        exhausted = False

        def __iter__(self):
            until(lambda: len(calls) == 1)
            for value in (10, 20):
                for frame in [-1] + [value] * 5 + [0] * 8:
                    yield np.full_like(PCM, frame)
                assert model.started.wait(1)
            # 两句都已落盘，远端还没完成第一次推理。
            assert len(list(tmp_path.glob("*.wav"))) == 2 and len(model.audio) == 1
            model.release.set()
            self.exhausted = True
            yield np.zeros_like(PCM)

    with service(app) as cfg:
        cfg.asr.remote.timeout = 2
        monkeypatch.setattr(cli, "_detector_from", lambda args: (cfg, Wake()))
        monkeypatch.setattr("catman_io.vad.SileroVAD", lambda **kw: None)
        monkeypatch.setattr("catman_io.pipeline.WavFrames", lambda *a, **kw: Recordings())
        try:
            assert cli.main(["listen", "--wav", "audio.wav", "--out-dir", str(tmp_path)]) == 0
        finally:
            model.release.set()
        output = capsys.readouterr().out
        assert output.index("句子1") < output.index("句子2")
        assert calls == [("GET", "/v1/asr", True)]
        assert [max(pcm) for pcm in model.audio] == [10, 20]


def test_http_only_discovers_verbatim_address_and_does_not_open_ws(tmp_path, monkeypatch):
    app = web.Application()
    calls = instrument(app)

    async def direct(request):
        assert request.raw_path == "/pod/54/custom%3Aroute"
        assert await request.read() == PCM.tobytes()
        return web.json_response(result(len(PCM)))

    app.router.add_post("/pod/54/{route}", direct)
    secret = tmp_path / "token"
    secret.write_text(TOKEN + "\n")
    monkeypatch.delenv(TOKEN_ENV)
    monkeypatch.setenv(TOKEN_ENV + "_FILE", str(secret))
    with service(app) as direct_cfg, gateway() as (gw, cfg):
        gw.url = direct_cfg.asr.remote.url.replace("/v1/asr", "/pod/54/custom%3Aroute")
        rec = RemoteRecognizer(cfg.asr.remote)
        assert rec.transcribe(PCM).text == "直連"
        assert rec.transport.loop is None
        rec.close()
        assert calls == [("POST", "/pod/54/custom:route", True)] and gw.calls == [True]


def test_discovery_rejects_missing_or_wrong_token(monkeypatch, caplog):
    async def probe():
        async with TestClient(TestServer(Gateway().app)) as client:
            assert (await client.get("/asr/endpoint")).status == 401
            assert (
                await client.get("/asr/endpoint", headers={"Authorization": "Bearer invalid"})
            ).status == 401

    asyncio.run(probe())
    with gateway() as (gw, cfg):
        monkeypatch.delenv(TOKEN_ENV)
        with pytest.raises(ConfigError):
            RemoteRecognizer(cfg.asr.remote)
        assert not gw.calls
        monkeypatch.setenv(TOKEN_ENV, TOKEN + "-wrong")
        with RemoteRecognizer(cfg.asr.remote) as rec:
            for _ in range(2):
                with pytest.raises(RemoteError, match="401") as caught:
                    rec.seal(PCM).result()
                assert not isinstance(caught.value, RemoteUnavailable)
            with pytest.raises(RemoteError, match="401"):
                rec.transcribe(PCM)
            assert gw.calls == [False] and not gw.posts
        assert TOKEN not in caplog.text + str(caught.value)
        assert "private credentials" not in caplog.text + str(caught.value)


@pytest.mark.parametrize(
    "bad",
    [
        {"status": "busy"},
        {"model": "different"},
        {"url": None},
        {"url": "https://"},
        {"url": "http://example.net/v1/asr"},
        {"url": "wss://host/v1/asr"},
        {"url": "https://user:" + TOKEN + "@host/v1/asr"},
        {"url": "https://@host/asr"},
        {"url": "https://host/v1/asr?" + TOKEN},
        {"url": "https://host/v1/asr#"},
        {"url": "https://host/" + TOKEN},
        {"url": "https://host:70000/v1/asr"},
        {"url": "https://host:/v1/asr"},
        {"url": "https://invalid|host/v1/asr"},
        {"url": "https://host/v1/%ZZ"},
    ],
)
def test_bad_discovery_is_terminal_and_redacted(bad, caplog):
    with gateway() as (gw, cfg):
        gw.override = bad
        with RemoteRecognizer(cfg.asr.remote) as rec:
            for _ in range(2):
                with pytest.raises(RemoteError) as caught:
                    rec.seal(PCM).result()
                assert not isinstance(caught.value, RemoteUnavailable)
                assert TOKEN not in caplog.text + repr(caught.value)
        assert gw.calls == [True] and not gw.posts


@pytest.mark.parametrize("key", ["discovery_url", "fallback_url", "url"])
@pytest.mark.parametrize("address", ["http://host/api", "https://x/?", "https://user@host/", "https://x/#id"])
def test_entry_url_validation(key, address):
    with pytest.raises(ConfigError, match=key):
        RemoteRecognizer(RemoteAsrConfig(**{key: address}))


@pytest.mark.parametrize("variant", ["redirect", "oversize", "invalid_json"])
def test_discovery_rejects_redirect_and_invalid_body(variant, caplog):
    with service(make_app(Model(), TOKEN)) as direct, gateway() as (gw, cfg):
        if variant == "redirect":
            gw.response = lambda: web.Response(status=307, headers={"Location": direct.asr.remote.url})
        elif variant == "oversize":
            gw.response = lambda: web.Response(body=b" " * CHUNK_BYTES + TOKEN.encode())
        else:
            gw.response = lambda: web.Response(text=TOKEN)
        with RemoteRecognizer(cfg.asr.remote) as rec:
            with pytest.raises(RemoteError) as caught:
                rec.seal(PCM).result()
            assert not isinstance(caught.value, RemoteUnavailable)
        assert not gw.posts and gw.calls == [True] and TOKEN not in str(caught.value) + caplog.text


def test_no_second_audio_until_ready_even_with_an_immediate_followup():
    # 模拟服务端网络延迟。第一句应先返回结果，第二句不能抢在 ready 前发送。
    requested, queued = threading.Event(), threading.Event()
    early, events = [], []

    async def serve(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        events.append("open")
        for i in (1, 2):
            data = await ws.receive_bytes()
            events.append(data)
            events.append(await ws.receive_json())
            await ws.send_json(result(len(data) // 2, f"句子{i}"))
            events.append(await ws.receive_json())
            if i == 1:
                requested.set()
                assert await asyncio.to_thread(queued.wait, 2)
                try:
                    early.append(await ws.receive(timeout=0.12))
                except asyncio.TimeoutError:
                    pass
            await ws.send_json({"op": "ready"})
            events.append("ready")
        await ws.receive()
        return ws

    app = web.Application()
    app.router.add_get("/pod/9/private", serve)
    with service(app) as instance, gateway() as (gw, cfg):
        gw.url = instance.asr.remote.url.replace("/v1/asr", "/pod/9/private")
        with RemoteRecognizer(cfg.asr.remote) as rec:
            first = rec.seal(PCM)
            assert requested.wait(2)
            assert first.result().text == "句子1"
            rec.cancel()
            second = rec.seal(PCM + 1)
            queued.set()
            assert second.result().text == "句子2"
            until(lambda: events.count("ready") == 2)
        assert not early and events == [
            "open",
            PCM.tobytes(),
            {"op": "recognize", "samples": len(PCM)},
            {"op": "reset"},
            "ready",
            (PCM + 1).tobytes(),
            {"op": "recognize", "samples": len(PCM)},
            {"op": "reset"},
            "ready",
        ]
        assert gw.calls == [True] and not gw.posts


@pytest.mark.parametrize("fault", ["no_ready", "wrong_ready", "disconnect"])
def test_failed_reset_preserves_result_and_forces_clean_connection(fault):
    uploads = []

    async def serve(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        data = await ws.receive_bytes()
        uploads.append(data)
        assert (await ws.receive_json())["samples"] == len(data) // 2
        await ws.send_json(result(len(data) // 2))
        assert await ws.receive_json() == {"op": "reset"}
        if len(uploads) > 1:
            await ws.send_json({"op": "ready"})
        elif fault == "wrong_ready":
            await ws.send_json(result(len(data) // 2, "殘留結果"))
        elif fault == "disconnect":
            await ws.close()
            return ws
        await ws.receive()
        return ws

    app = web.Application()
    app.router.add_get("/v1/asr", serve)
    with service(app) as direct, gateway() as (gw, cfg):
        gw.url = direct.asr.remote.url
        cfg.asr.remote.timeout = 0.3
        with RemoteRecognizer(cfg.asr.remote) as rec:
            assert rec.seal(PCM).result().text == "直連"
            until(lambda: len(gw.calls) == 2)
            assert rec.seal(PCM + 1).result().text == "直連"
        assert uploads == [PCM.tobytes(), (PCM + 1).tobytes()] and not gw.posts


def test_client_handles_ping_and_detects_dead_peer_without_user_audio(monkeypatch):
    monkeypatch.setattr(remote_transport, "HEARTBEAT_SECONDS", 0.16)
    calls, frames = [], []

    async def peer(request):
        ws = web.WebSocketResponse(autoping=False)
        await ws.prepare(request)
        calls.append(request.path)
        await ws.ping(b"server")
        async for msg in ws:
            frames.append(msg.type)
            if msg.type == aiohttp.WSMsgType.PING:
                if frames.count(msg.type) <= 2:
                    await ws.pong(msg.data)
                # 第三次故意不回，设备应该自己发现掉线。
        return ws

    app = web.Application()
    app.router.add_get("/v1/asr", peer)
    with service(app) as direct, gateway() as (gw, cfg):
        gw.url = direct.asr.remote.url
        with RemoteRecognizer(cfg.asr.remote):
            until(lambda: len(calls) == 2)
            assert gw.calls == [True, True] and not gw.posts
            assert frames[0] == aiohttp.WSMsgType.PONG and frames.count(aiohttp.WSMsgType.PING) == 3
            assert not set(frames) - {aiohttp.WSMsgType.PING, aiohttp.WSMsgType.PONG}


@pytest.mark.parametrize("end", ["cancel", "timeout", "late_worker"])
def test_cancel_or_timeout_discards_inflight_audio_and_reconnects(end):
    model = Model()
    model.release.clear()
    with service(make_app(model, TOKEN)) as direct, gateway() as (gw, cfg):
        gw.url = direct.asr.remote.url
        cfg.asr.remote.timeout = 0.35
        with RemoteRecognizer(cfg.asr.remote) as rec:
            try:
                first = rec.seal(PCM)
                assert model.started.wait(2)
                if end == "cancel":
                    rec.cancel()
                    with pytest.raises(RemoteError, match="cancelled"):
                        first.result()
                else:
                    if end == "late_worker":
                        # 即使 worker 还没取结果，直连耗尽时间后也不应另起一次 HTTP 上传。
                        until(first._result.done)
                    with pytest.raises(RemoteUnavailable, match="timeout"):
                        first.result()
            finally:
                model.release.set()
            until(lambda: len(gw.calls) == 2)
            assert rec.seal(PCM + 50).result().text == "句子2"
            assert len(model.audio) == 2 and np.array_equal(model.audio[1], PCM + 50)
            assert not gw.posts


def test_backoff_grows_caps_and_adds_jitter(monkeypatch):
    monkeypatch.setattr(remote_transport.random, "uniform", lambda a, b: b)
    assert [remote_transport._backoff(i) for i in (0, 1, 2, 3, 1000)] == [0.5, 1, 2, 4, 30]
    monkeypatch.setattr(remote_transport.random, "uniform", lambda a, b: a)
    assert remote_transport._backoff(0) == 0.25 and remote_transport._backoff(1000) == 15


def test_discovery_outage_uses_fixed_post_once_and_recovers_in_background(monkeypatch):
    model = Model()
    direct = make_app(model, TOKEN)
    calls = instrument(direct)
    delays = []

    def delay(n):
        delays.append(n)
        return 0.08

    monkeypatch.setattr(remote_transport, "_backoff", delay)
    with service(direct) as instance, gateway() as (gw, cfg):
        gw.status = 503
        gw.url = instance.asr.remote.url
        with RemoteRecognizer(cfg.asr.remote) as rec:
            until(lambda: len(delays) >= 2)
            assert delays[:2] == [0, 1] and not calls
            stream = rec.seal(PCM)
            assert stream.result().text == "固定入口" and stream.fallback
            assert gw.posts == [("/asr/v1/asr", PCM.tobytes())]
            gw.status = 200
            until(lambda: len(calls) == 1)
            assert not model.audio
            assert rec.seal(PCM + 1).result().text == "句子1"
            assert np.array_equal(model.audio[0], PCM + 1) and len(gw.posts) == 1


@pytest.mark.parametrize("status", [404, 410])
def test_stale_instance_during_rollout_is_rediscovered_without_replaying_audio(status):
    retired = web.Application()
    model = Model()
    with gateway() as (gw, cfg), service(make_app(model, TOKEN)) as new:

        async def gone(request):
            gw.url = new.asr.remote.url
            return web.Response(status=status)

        retired.router.add_get("/v1/asr", gone)
        with service(retired) as old:
            gw.url = old.asr.remote.url
            with RemoteRecognizer(cfg.asr.remote) as rec:
                with pytest.raises(RemoteError, match=str(status)) as caught:
                    rec.seal(PCM).result()
                assert not isinstance(caught.value, RemoteUnavailable)
                until(lambda: rec.transport._link is not None)
                assert not model.audio and not gw.posts and gw.calls == [True, True]
                assert rec.seal(PCM + 1).result().text == "句子1"
                assert np.array_equal(model.audio[0], PCM + 1)


@pytest.mark.parametrize("socket_mode", [True, False])
@pytest.mark.parametrize("fallback", ["derived", "off", "explicit"])
def test_direct_service_outage_uses_only_one_fixed_post(socket_mode, fallback):
    app = web.Application()

    async def busy(request):
        return web.Response(status=503)

    app.router.add_route("*", "/v1/asr", busy)
    calls = instrument(app)
    with service(app) as direct, gateway() as (gw, cfg):
        gw.url = direct.asr.remote.url
        if fallback == "explicit":
            cfg.asr.remote.fallback_url = cfg.asr.remote.discovery_url.replace("/asr/endpoint", "/explicit")
        elif fallback == "off":
            cfg.asr.remote.fallback_url = ""
        rec = RemoteRecognizer(cfg.asr.remote)
        try:
            if socket_mode:
                rec.start()

            def send():
                return rec.seal(PCM).result() if socket_mode else rec.transcribe(PCM)

            if fallback == "off":
                with pytest.raises(RemoteUnavailable, match="503"):
                    send()
                assert not gw.posts
            else:
                assert send().text == "固定入口"
                path = "/explicit" if fallback == "explicit" else "/asr/v1/asr"
                assert gw.posts == [(path, PCM.tobytes())]
            assert calls == [("GET" if socket_mode else "POST", "/v1/asr", True)]
        finally:
            rec.close()


def test_shutdown_during_discovery_releases_background_thread():
    waiting = threading.Event()
    release = threading.Event()

    async def slow(request):
        waiting.set()
        await asyncio.to_thread(release.wait, 3)
        return web.Response(status=503)

    app = web.Application()
    app.router.add_get("/asr/endpoint", slow)
    with service(app) as cfg:
        cfg.asr.remote.discovery_url = cfg.asr.remote.url.replace("/v1/asr", "/asr/endpoint")
        cfg.asr.remote.timeout = 60
        rec = RemoteRecognizer(cfg.asr.remote)
        try:
            rec.start()
            rec.start()
            assert waiting.wait(1)
            current = rec.seal(PCM)
            start = time.monotonic()
            rec.close()
            assert time.monotonic() - start < 1
            assert not rec.transport._thread.is_alive()
            with pytest.raises(RemoteError, match="cancelled"):
                current.result()
            with pytest.raises(RemoteError, match="closed"):
                rec.start()
        finally:
            release.set()
            rec.close()


def test_unauthorized_instance_never_forwards_audio_or_logs_secrets(caplog):
    caplog.set_level(logging.INFO)
    app = web.Application()

    async def reject(request):
        return web.Response(status=401, text=TOKEN)

    app.router.add_route("*", "/v1/asr", reject)
    requests = instrument(app)
    with service(app) as direct, gateway() as (gw, cfg):
        gw.url = direct.asr.remote.url
        with RemoteRecognizer(cfg.asr.remote) as rec:
            for _ in range(2):
                with pytest.raises(RemoteError, match="401") as caught:
                    rec.seal(PCM).result()
                assert not isinstance(caught.value, RemoteUnavailable)
            assert TOKEN not in caplog.text + repr(caught.value)
            assert not gw.posts and gw.calls == [True] and requests == [("GET", "/v1/asr", True)]


def test_no_secret_in_configured_paths_or_transcripts(caplog):
    with pytest.raises(ConfigError) as bad:
        RemoteRecognizer(RemoteAsrConfig(discovery_url=f"https://example.net/{TOKEN}"))
    assert TOKEN not in str(bad.value)

    async def echo(request):
        reply = result(len(PCM), "unexpected " + TOKEN)
        if request.method == "POST":
            await request.read()
            return web.json_response(reply)
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.receive_bytes()
        await ws.receive_json()
        await ws.send_json(reply)
        await ws.receive()
        return ws

    app = web.Application()
    app.router.add_route("*", "/v1/asr", echo)
    with service(app) as direct, gateway() as (gw, cfg):
        gw.url = direct.asr.remote.url
        with RemoteRecognizer(cfg.asr.remote) as rec:
            for send in (lambda: rec.transcribe(PCM), lambda: rec.seal(PCM).result()):
                with pytest.raises(RemoteError, match="invalid ASR response") as caught:
                    send()
                assert not isinstance(caught.value, RemoteUnavailable)
                assert TOKEN not in repr(caught.value) + caplog.text
        assert not gw.posts


def test_close_after_result_does_not_wait_for_reset_timeout():
    resetting = threading.Event()

    async def stall(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.receive_bytes()
        await ws.receive_json()
        await ws.send_json(result(len(PCM)))
        assert await ws.receive_json() == {"op": "reset"}
        resetting.set()
        await ws.receive()
        return ws

    app = web.Application()
    app.router.add_get("/v1/asr", stall)
    with service(app) as cfg:
        cfg.asr.remote.timeout = 60
        with RemoteRecognizer(cfg.asr.remote) as rec:
            assert rec.seal(PCM).result().text == "直連"
            assert resetting.wait(2)
            start = time.monotonic()
        assert time.monotonic() - start < 1
        assert not rec.transport._thread.is_alive()
