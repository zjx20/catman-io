"""回环验证 Voice 的声纹通道。不依赖真实模型、网关或密钥。"""

import asyncio
import json
import threading
from contextlib import contextmanager

import aiohttp
import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from catman_io.asr.protocol import MODEL as ASR
from catman_io.asr.remote import RemoteRecognizer
from catman_io.asr.server import make_app
from catman_io.pipeline import build_pipeline
from catman_io.tts.speaker import ListOutput
from catman_io.voice import VoiceDiscovery
from catman_io.voiceprint.protocol import DIM, ID_BYTES, MAX_SAMPLES, MIN_SAMPLES, MODEL, decode, encode
from catman_io.voiceprint.remote import SpeakerClient
from catman_io.voiceprint.server import CampPlus
from tests.test_asr_server import AUTH, TOKEN, Model
from tests.test_pipeline import CountingResponder
from tests.test_remote_asr import Detector, service, until
from tests.test_remote_connection import PCM, instrument
from tests.test_voice_discovery import gateway as gateway
from tests.test_voice_discovery import route

CLIP = np.arange(23040, dtype="<i2")
VECTOR = np.arange(DIM, dtype=np.float32)
ID = b"x" * ID_BYTES
PACKET = ID + CLIP.tobytes()


@contextmanager
def speaker(cfg, directory=None):
    cfg.voiceprint.enabled = True
    client = SpeakerClient(cfg, directory)
    client.start()
    try:
        yield client
    finally:
        client.close()
        assert not client._thread.is_alive()


def test_speaker_auth_contract_reuse_and_limits():
    audio = []

    def extract(signal):
        audio.append(signal)
        return VECTOR

    async def run():
        path = "/v1/speaker"
        async with TestClient(TestServer(make_app(Model(), TOKEN))) as client:
            assert (await client.get(path, headers=AUTH)).status == 404
        async with TestClient(TestServer(make_app(Model(), TOKEN, extractor=extract))) as client:
            assert (await (await client.get("/healthz")).json())["speaker"] == MODEL
            for headers in [{}, {"Authorization": "Bearer wrong"}]:
                with pytest.raises(aiohttp.WSServerHandshakeError, match="401"):
                    await client.ws_connect(path, headers=headers)
            async with client.ws_connect(path, headers=AUTH) as ws:
                await ws.send_bytes(ID + bytes(MIN_SAMPLES * 2))
                assert (await ws.receive_json())["error"] == "no_voice"
                for request in (PACKET, b"y" * ID_BYTES + np.ones(MAX_SAMPLES, dtype="<i2").tobytes()):
                    await ws.send_bytes(request)
                    result = await ws.receive_json()
                    assert result["id"] == request[:ID_BYTES].hex()
                    assert result["model"] == MODEL and result["op"] == "result"
                    assert result["samples"] == (len(request) - ID_BYTES) // 2
                    assert np.allclose(decode(result["embedding"]), VECTOR / np.linalg.norm(VECTOR))
            assert len(audio) == 2 and np.array_equal(audio[0], CLIP)
            for data in (b"", ID + bytes(100), PACKET[:-1], ID + bytes(2 * MAX_SAMPLES + 2)):
                async with client.ws_connect(path, headers=AUTH) as ws:
                    await ws.send_bytes(data)
                    assert (await ws.receive_json()) == {"error": "invalid_pcm"}
            async with client.ws_connect(path, headers=AUTH) as ws:
                await ws.send_str('{"op":"reset"}')
                assert (await ws.receive_json()) == {"error": "invalid_request"}
            assert len(audio) == 2

    asyncio.run(run())


def test_busy_speaker_does_not_block_asr_or_queue_more_inference():
    started, release = threading.Event(), threading.Event()

    def extract(_):
        started.set()
        assert release.wait(5)
        return VECTOR

    async def run():
        app = make_app(Model(), TOKEN, max_clients=2, extractor=extract)
        async with TestClient(TestServer(app)) as client:
            first = await client.ws_connect("/v1/speaker", headers=AUTH)
            second = await client.ws_connect("/v1/speaker", headers=AUTH)
            try:
                await first.send_bytes(PACKET)
                assert await asyncio.to_thread(started.wait, 2)
                await second.send_bytes(PACKET)
                assert (await asyncio.wait_for(second.receive_json(), 1))["error"] == "busy"
                res = await client.post("/v1/asr", data=CLIP.tobytes(), headers=AUTH)
                assert (await res.json())["text"] == "句子1"
                with pytest.raises(aiohttp.WSServerHandshakeError, match="503"):
                    await client.ws_connect("/v1/speaker", headers=AUTH)
            finally:
                release.set()
            assert (await first.receive_json())["op"] == "result"

    asyncio.run(run())


def test_pipeline_preconnects_both_services_and_reuses_auth(gateway, monkeypatch):
    gw, cfg = gateway
    cfg.voiceprint.enabled = True
    cfg.tts.backend = "none"
    monkeypatch.setattr("catman_io.pipeline.WakeWordDetector", lambda *args, **kwargs: Detector())
    monkeypatch.setattr("catman_io.pipeline.SileroVAD", lambda **kwargs: None)
    app = make_app(Model(), TOKEN, extractor=lambda _: VECTOR, max_clients=1)
    calls = instrument(app)
    with service(app) as instance:
        gw.services = {"speaker": route(instance, "speaker", MODEL), "asr": route(instance, "asr", ASR)}

        def frames():
            until(lambda: pipe.voiceprints._link and pipe.asr.transport._link)
            member = pipe.voiceprints.profiles.save("阿竹", [VECTOR] * 3)
            for index in (1, 2):
                assert pipe.voiceprints.identify(CLIP).result(2).member == member
                assert pipe.asr.seal(PCM).result().text == f"句子{index}"
            assert sorted(calls) == [("GET", "/v1/asr", True), ("GET", "/v1/speaker", True)]
            assert gw.calls == [True]
            yield PCM

        pipe = build_pipeline(cfg, frames=frames(), output=ListOutput(), responder=CountingResponder())
        pipe.run()
        assert not pipe.voiceprints._thread.is_alive()


def test_absent_or_wrong_model_is_guest_then_recovers_without_hurting_asr(gateway):
    gw, cfg = gateway
    app = make_app(Model(), TOKEN, extractor=lambda _: VECTOR)
    calls = instrument(app)
    with service(app) as instance:
        gw.services = {"asr": route(instance, "asr", ASR)}
        directory = VoiceDiscovery(cfg.voice)
        with RemoteRecognizer(cfg.asr.remote, directory=directory) as asr, speaker(cfg, directory) as sc:
            until(lambda: sc._error is not None)
            assert sc.identify(CLIP).result(1).member is None
            gw.services["speaker"] = route(instance, "speaker", "other-v1")
            until(lambda: len(gw.calls) >= 2)
            assert sc.identify(CLIP).result(1).member is None
            assert asr.seal(PCM).result().text == "句子1"
            assert not any(path == "/v1/speaker" for _, path, _ in calls)
            gw.services["speaker"] = route(instance, "speaker", MODEL)
            until(lambda: sc._link is not None)
            assert sc.sample(CLIP).result(1).shape == (DIM,)
            assert asr.seal(PCM).result().text == "句子2"
            assert len(calls) == 2


def test_rebuild_uses_fresh_speaker_endpoint(gateway):
    gw, cfg = gateway
    with service(make_app(Model(), TOKEN, extractor=lambda _: -VECTOR)) as replacement:
        cfg.voiceprint.enabled = True
        sc = SpeakerClient(cfg)
        try:
            with service(make_app(Model(), TOKEN, extractor=lambda _: VECTOR)) as original:
                gw.services["speaker"] = route(original, "speaker", MODEL)
                sc.start()
                assert np.allclose(sc.sample(CLIP).result(2), VECTOR / np.linalg.norm(VECTOR))
                gw.services["speaker"] = route(replacement, "speaker", MODEL)
            url = gw.services["speaker"]["url"]
            until(lambda: sc._link and str(sc._link.endpoint.url) == url)
            assert np.allclose(sc.sample(CLIP).result(2), -VECTOR / np.linalg.norm(VECTOR))
        finally:
            sc.close()


@pytest.mark.parametrize("fault", ["id", "samples", "model", "nan", "size", "junk", "timeout", "binary"])
def test_untrusted_responses_never_match_or_expose_secrets(gateway, caplog, fault):
    gw, cfg = gateway
    cfg.voiceprint.timeout = 0.25

    async def respond(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        data = await ws.receive_bytes()
        response = dict(
            op="result", model=MODEL, id=data[:ID_BYTES].hex(), samples=len(CLIP), embedding=encode(VECTOR)
        )
        if fault == "timeout":
            await ws.receive()
        elif fault == "binary":
            await ws.send_bytes(TOKEN.encode())
        elif fault == "junk":
            await ws.send_str(TOKEN)
        else:
            if fault == "nan":
                response["embedding"] = "/" * 1024
            elif fault == "size":
                response["embedding"] = TOKEN
            else:
                response[fault] = TOKEN
            await ws.send_str(json.dumps(response))
        return ws

    app = web.Application()
    app.router.add_get("/v1/speaker", respond)
    with service(app) as endpoint:
        gw.services["speaker"] = route(endpoint, "speaker", MODEL)
        with speaker(cfg) as sc:
            sc.profiles.save("阿橙", [VECTOR] * 3)
            until(lambda: sc._link)
            assert sc.identify(CLIP).result(2).member is None
    assert TOKEN not in caplog.text and encode(VECTOR) not in caplog.text and "阿橙" not in caplog.text


def test_model_must_match_checksum_before_loading(tmp_path, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "sherpa_onnx", object())
    path = tmp_path / "wrong.onnx"
    path.write_bytes(b"not this model")
    with pytest.raises(ValueError, match="checksum"):
        CampPlus(path)
