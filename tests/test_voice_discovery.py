"""用回环网关、真实 v1 服务和替代后端验证统一发现。"""

import json
from contextlib import ExitStack, contextmanager

import numpy as np
import pytest
from aiohttp import web

from catman_io import voice_transport
from catman_io.asr import create_recognizer
from catman_io.asr.protocol import MODEL
from catman_io.asr.server import make_app as asr_app
from catman_io.cli import main
from catman_io.config import Config, ConfigError
from catman_io.pipeline import build_pipeline
from catman_io.tts import create_synthesizer
from catman_io.tts.pokka_model import MODEL as TTS_MODEL
from catman_io.tts.server import make_app as tts_app
from catman_io.tts.speaker import ListOutput
from catman_io.voice import RemoteError, RemoteUnavailable, VoiceDiscovery
from tests.test_asr_server import AUTH, TOKEN
from tests.test_asr_server import Model as AsrModel
from tests.test_pipeline import CountingResponder
from tests.test_remote_asr import Detector, service, until
from tests.test_remote_connection import PCM, instrument, result
from tests.test_tts_server import Model as TtsModel

ENV = "CATMAN_IO_VOICE_TOKEN"


class Gateway:
    def __init__(self):
        self.calls = []
        self.services = {}
        self.status = 200
        self.app = web.Application()
        self.app.router.add_get("/voice/endpoint", self.discover)

    async def discover(self, request):
        authorized = request.headers.get("Authorization") == AUTH["Authorization"]
        self.calls.append(authorized)
        if not authorized:
            return web.Response(status=401, text=TOKEN)
        return web.json_response(
            {"status": "ok", "services": self.services},
            status=self.status,
            headers={"Cache-Control": "no-store"},
        )


@pytest.fixture
def gateway(monkeypatch, tmp_path):
    gw = Gateway()
    key = tmp_path / "key"
    key.write_text(TOKEN + "\n")
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setenv(ENV + "_FILE", str(key))
    monkeypatch.setenv("CATMAN_IO_ASR_TOKEN", "wrong")
    monkeypatch.setenv("CATMAN_IO_TTS_TOKEN", "wrong")
    monkeypatch.setattr(voice_transport, "_backoff", lambda n: 0.05)
    with service(gw.app) as cfg:
        cfg.voice.discovery_url = cfg.asr.remote.url.replace("/v1/asr", "/voice/endpoint")
        cfg.asr.remote.url = cfg.tts.remote.url = ""
        cfg.tts.backend = "remote"
        cfg.journal.enabled = False
        cfg.data_dir = str(tmp_path)
        yield gw, cfg


def route(instance, name, model):
    url = instance.asr.remote.url.replace("/v1/asr", f"/v1/{name}")
    return {"model": model, "url": url}


@contextmanager
def clients(cfg):
    directory = VoiceDiscovery(cfg.voice)
    with ExitStack() as stack:
        rec = stack.enter_context(create_recognizer(cfg, directory=directory))
        tts = create_synthesizer(cfg, directory=directory)
        stack.callback(tts.close)
        tts.start()
        yield rec, tts


def test_pipeline_shares_discovery_from_start_through_multiple_turns(gateway, monkeypatch):
    gw, cfg = gateway
    a, b = asr_app(AsrModel(), TOKEN), tts_app(TtsModel(), TOKEN)
    asr_calls, tts_calls = instrument(a), instrument(b)
    monkeypatch.setattr("catman_io.pipeline.WakeWordDetector", lambda *a, **kw: Detector())
    monkeypatch.setattr("catman_io.pipeline.SileroVAD", lambda **kw: None)
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "")
    with service(a) as first, service(b) as second:
        gw.services = {
            "asr": route(first, "asr", MODEL),
            "tts": route(second, "tts", TTS_MODEL),
            "speaker": {"anything": True},
        }

        def frames():
            until(lambda: asr_calls and tts_calls)
            assert gw.calls == [True]
            for index in (1, 2):
                assert pipe.asr.seal(PCM).result().text == f"句子{index}"
                assert len(pipe.tts.synthesize("早晨呀。")) == 320
            assert pipe.asr.transcribe(PCM).text == "句子3"
            assert gw.calls == [True]
            yield np.zeros_like(PCM)

        pipe = build_pipeline(cfg, frames=frames(), output=ListOutput(), responder=CountingResponder())
        pipe.run()
        assert asr_calls == [("GET", "/v1/asr", True), ("POST", "/v1/asr", True)]
        assert tts_calls == [("GET", "/v1/tts", True)]
        for transport in (pipe.asr.transport, pipe.tts.transport):
            assert transport.loop.is_closed() and not transport._thread.is_alive()
        assert not pipe.asr.transport.directory._listeners


@pytest.mark.parametrize("move_asr", [False, True])
def test_tts_redeployment_only_rotates_changed_sockets_between_sentences(gateway, move_asr):
    gw, cfg = gateway
    model = AsrModel()
    a, b = asr_app(model, TOKEN), asr_app(AsrModel(), TOKEN)
    calls_a, calls_b = instrument(a), instrument(b)
    with service(a) as first, service(b) as second, ExitStack() as old:
        tts1 = old.enter_context(service(tts_app(TtsModel(), TOKEN)))
        with service(tts_app(TtsModel(), TOKEN)) as tts2:
            gw.services = {"asr": route(first, "asr", MODEL), "tts": route(tts1, "tts", TTS_MODEL)}
            with clients(cfg) as (rec, tts):
                assert tts.synthesize("一").size == 320
                link = tts.transport._link
                model.release.clear()
                try:
                    current = rec.seal(PCM)
                    assert model.started.wait(2)
                    gw.services["tts"] = route(tts2, "tts", TTS_MODEL)
                    if move_asr:
                        gw.services["asr"] = route(second, "asr", MODEL)
                    old.close()
                    until(lambda: tts.transport._link and tts.transport._link is not link)
                    assert not calls_b and gw.calls == [True, True]
                    assert tts.synthesize("二").size == 320
                finally:
                    model.release.set()
                assert current.result().text == "句子1"
                if move_asr:
                    until(lambda: calls_b)
                assert rec.seal(PCM).result().text == ("句子1" if move_asr else "句子2")
                assert len(calls_a) == 1 and len(calls_b) == int(move_asr)
                assert gw.calls == [True, True]


def test_missing_capability_recovers_without_reconnecting_available_service(gateway):
    gw, cfg = gateway
    app = tts_app(TtsModel(), TOKEN)
    calls = instrument(app)
    with service(app) as first, service(asr_app(AsrModel(), TOKEN)) as second:
        gw.services = {"tts": route(first, "tts", TTS_MODEL)}
        with clients(cfg) as (rec, tts):
            assert tts.synthesize("一").size == 320
            with pytest.raises(RemoteUnavailable):
                rec.seal(PCM).result()
            gw.services["asr"] = route(second, "asr", MODEL)
            until(lambda: rec.transport._link)
            assert rec.seal(PCM).result().text == "句子1"
            assert len(calls) == 1 and tts.synthesize("二").size == 320


def test_unified_auth_failure_does_not_retry_or_disclose_token(gateway, monkeypatch, caplog):
    gw, cfg = gateway
    monkeypatch.setenv(ENV, TOKEN + "-invalid")
    with clients(cfg) as (rec, tts):
        for call in [lambda: rec.seal(PCM).result(), lambda: tts.synthesize("秘密")]:
            with pytest.raises(RemoteError, match="401") as err:
                call()
            assert not isinstance(err.value, RemoteUnavailable)
            assert TOKEN not in str(err.value) + caplog.text
        assert gw.calls == [False]
    monkeypatch.delenv(ENV)
    monkeypatch.delenv(ENV + "_FILE")
    with pytest.raises(ConfigError, match=ENV):
        create_synthesizer(cfg)


@pytest.mark.parametrize("bad", [{"model": ""}, {"url": "http://host/v1/tts"}, {"url": "https://u@host/"}])
def test_invalid_service_is_fatal_only_for_that_service(gateway, bad):
    gw, cfg = gateway
    with service(asr_app(AsrModel(), TOKEN)) as app:
        gw.services = {
            "asr": route(app, "asr", MODEL),
            "tts": {"model": "other", "url": "https://example.invalid/speech", **bad},
        }
        with clients(cfg) as (rec, tts):
            assert rec.seal(PCM).result().text == "句子1"
            with pytest.raises(RemoteError) as error:
                tts.synthesize("私密訊息")
            assert not isinstance(error.value, RemoteUnavailable)
            assert gw.calls == [True]


def test_provider_can_change_both_models_and_paths_without_changing_device(gateway, tmp_path):
    gw, cfg = gateway

    async def transcribe(req):
        pcm = await req.read()
        return web.json_response({**result(len(pcm) // 2), "model": "vendor-asr-v2"})

    async def speech(req):
        ws = web.WebSocketResponse()
        await ws.prepare(req)
        async for frame in ws:
            msg = frame.json()
            assert "voice" not in msg and msg["lang"] == "yue"
            await ws.send_json(
                dict(
                    op="start",
                    id=msg["id"],
                    model="vendor-tts-v3",
                    voice="neutral",
                    format="s16le",
                    rate=16000,
                    channels=1,
                )
            )
            await ws.send_bytes(PCM.tobytes())
            await ws.send_json(dict(op="done", id=msg["id"], samples=len(PCM)))
        return ws

    app = web.Application()
    calls = instrument(app)
    app.router.add_post("/pod/abc/listen", transcribe)
    app.router.add_get("/pod/xyz/speak", speech)
    with service(app) as instance:
        base = instance.asr.remote.url.removesuffix("/v1/asr")
        gw.services = {
            "asr": {"model": "vendor-asr-v2", "url": base + "/pod/abc/listen"},
            "tts": {"model": "vendor-tts-v3", "url": base + "/pod/xyz/speak"},
        }
        r = create_recognizer(cfg)
        assert r.transcribe(PCM).model == "vendor-asr-v2"
        gw.services["asr"]["model"] = "wrong-v1"
        with pytest.raises(RemoteError, match="model"):
            r.transcribe(PCM)
        r.close()
        conf = tmp_path / "config.yaml"
        conf.write_text(f"voice:\n  discovery_url: {cfg.voice.discovery_url}\ntts:\n  backend: remote\n")
        output = tmp_path / "reply.wav"
        assert main(["say", "-c", str(conf), "-o", str(output), "早晨。你好。"]) == 0
        from catman_io.audio.frames import read_wav

        np.testing.assert_array_equal(read_wav(output), np.tile(PCM, 2))
        assert calls == [("POST", "/pod/abc/listen", True)] * 2 + [("GET", "/pod/xyz/speak", True)]


def test_only_live_and_no_tts_skip_discovery_and_credentials(gateway, monkeypatch):
    from tests.test_live import FakeSocket

    gw, cfg = gateway
    monkeypatch.delenv(ENV + "_FILE")
    monkeypatch.setattr("catman_io.pipeline.WakeWordDetector", lambda *a, **kw: Detector())
    monkeypatch.setattr("catman_io.pipeline.SileroVAD", lambda **kw: None)
    monkeypatch.setattr("catman_io.stream.gemini.GeminiSocket", lambda _: FakeSocket())
    cfg.live.enabled, cfg.tts.backend = True, "none"
    pipe = build_pipeline(cfg, frames=[], output=ListOutput())
    pipe.run()
    assert pipe.asr is pipe.tts is None and not gw.calls


def test_voice_and_legacy_discovery_are_exclusive(tmp_path):
    path = tmp_path / "voice.yaml"
    path.write_text(
        "voice:\n  discovery_url: https://gw/voice/endpoint\n"
        "asr:\n  remote:\n    discovery_url: https://gw/asr/endpoint\n"
    )
    with pytest.raises(ConfigError, match="voice.discovery_url"):
        Config.load(path)


def test_provider_adapters_share_v1_validation_and_health(gateway):
    gw, cfg = gateway
    from urllib.request import ProxyHandler, build_opener

    a = asr_app(AsrModel(), TOKEN, model_id="other-asr-v2")
    b = tts_app(TtsModel(), TOKEN, model_id="other-tts-v4", voice="catman")
    with service(a) as first, service(b) as second:
        gw.services = {
            "asr": route(first, "asr", "other-asr-v2"),
            "tts": route(second, "tts", "other-tts-v4"),
        }
        for item in gw.services.values():
            url = item["url"].split("/v1/")[0] + "/healthz"
            with build_opener(ProxyHandler({})).open(url, timeout=1) as res:
                assert json.load(res)["model"] == item["model"]
        with clients(cfg) as (rec, tts):
            stream = rec.seal(PCM)
            tr = stream.result()
            assert tr.text == "句子1" and stream.stats(tr)["model"] == "other-asr-v2"
            assert rec.transcribe(PCM).model == "other-asr-v2"
            assert tts.synthesize("你好。").size == 320
            cfg.tts.remote.voice = "ko-f"
            with pytest.raises(RemoteError, match="rejected"):
                tts.synthesize("唔啱音色。")
            assert gw.calls == [True]


def test_unified_discovery_never_guesses_fallback_path(gateway):
    gw, cfg = gateway
    gw.status = 503
    with create_recognizer(cfg) as rec:
        with pytest.raises(RemoteUnavailable, match="503"):
            rec.seal(PCM).result()
    with service(asr_app(AsrModel(), TOKEN)) as instance:
        cfg.asr.remote.fallback_url = instance.asr.remote.url
        with create_recognizer(cfg) as rec:
            stream = rec.seal(PCM)
            assert stream.result().text == "句子1" and stream.fallback


def test_live_only_with_remote_tts_uses_only_the_tts_entry(gateway, monkeypatch):
    from tests.test_live import FakeSocket

    gw, cfg = gateway
    monkeypatch.setattr("catman_io.pipeline.WakeWordDetector", lambda *a, **kw: Detector())
    monkeypatch.setattr("catman_io.pipeline.SileroVAD", lambda **kw: None)
    monkeypatch.setattr("catman_io.stream.gemini.GeminiSocket", lambda _: FakeSocket())
    cfg.live.enabled = True
    app = asr_app(AsrModel(), TOKEN)
    calls = instrument(app)

    def frames():
        until(lambda: pipe.tts.transport._link)
        assert pipe.asr is None
        assert pipe.tts.synthesize("你好").size == 320
        yield np.zeros_like(PCM)

    with service(app) as first, service(tts_app(TtsModel(), TOKEN)) as second:
        gw.services = {"asr": route(first, "asr", MODEL), "tts": route(second, "tts", TTS_MODEL)}
        pipe = build_pipeline(cfg, frames=frames(), output=ListOutput())
        pipe.run()
    assert not calls and gw.calls == [True]


def test_voice_example_is_opt_in_and_does_not_change_existing_routing():
    cfg = Config.load("config.voice.yaml")
    assert cfg.voice.discovery_url.endswith("/voice/endpoint") and cfg.voice.token_env == ENV
    assert cfg.tts.backend == cfg.asr.backend == "remote"
    assert not cfg.uses_live and not cfg.tts.remote.fallback_to_edge
    assert not cfg.tts.remote.voice
    for path in ("config.example.yaml", "config.remote.yaml", "config.hybrid.yaml", "config.live.yaml"):
        old = Config.load(path)
        assert not old.voice.discovery_url and old.tts.backend == "edge"
