"""通过普通浏览器 HTTP 接口测试试听，推理和发现都在回环地址。"""

import asyncio
import base64
import io
import json
import os
import re
import wave

import pytest
from aiohttp.test_utils import TestClient, TestServer

from catman_io.asr import Transcript
from catman_io.asr.protocol import MODEL
from catman_io.asr.server import make_app as asr_app
from catman_io.config import ConfigError, VoiceConfig
from catman_io.tts.pokka_model import MODEL as TTS_MODEL
from catman_io.tts.server import make_app as tts_app
from catman_io.voice import RemoteError, RemoteUnavailable
from scripts import voice_preview as preview
from tests.test_asr_server import TOKEN
from tests.test_asr_server import Model as Recognizer
from tests.test_remote_asr import service
from tests.test_tts_server import Model as Synthesizer
from tests.test_voice_discovery import Gateway, route

TEXT = "早晨呀！"
AUDIO = b"\x42\x01" * 1600


def test_voice_env_file_is_data_and_requires_a_pair(tmp_path, monkeypatch):
    path = tmp_path / "config.env"
    endpoint = "https://gateway.example.com/voice/endpoint"
    original = "original-environment-token"
    monkeypatch.setenv(preview.TOKEN, original)
    monkeypatch.delenv(preview.ENDPOINT, raising=False)
    for bad in ("", f"CNB_VOICE_ENDPOINT={endpoint}", f"CNB_VOICE_TOKEN={TOKEN}"):
        path.write_text(bad)
        with pytest.raises(ConfigError) as err:
            preview.voice_config(path)
        assert TOKEN not in str(err.value) and os.environ[preview.TOKEN] == original

    path.write_text(
        f'\ufeffCNB_VOICE_ENDPOINT="{endpoint}"\r\nCNB_VOICE_TOKEN={TOKEN}=#ok\r\nIGNORED=$(exit 1)\n'
    )
    cfg = preview.voice_config(path)
    assert cfg.discovery_url == endpoint and os.environ[cfg.token_env] == TOKEN + "=#ok"
    assert TOKEN not in repr(cfg)
    monkeypatch.setenv(preview.ENDPOINT, endpoint)
    assert preview.voice_config(None) == cfg


@pytest.fixture
def provider(monkeypatch):
    gw, rec, synth = Gateway(), Recognizer(), Synthesizer([AUDIO, AUDIO])
    monkeypatch.setenv(preview.TOKEN, TOKEN)
    with (
        service(gw.app) as router,
        service(asr_app(rec, TOKEN)) as asr,
        service(tts_app(synth, TOKEN)) as tts,
    ):
        gw.services = {"asr": route(asr, "asr", MODEL), "tts": route(tts, "tts", TTS_MODEL)}
        url = router.asr.remote.url.replace("/v1/asr", "/voice/endpoint")
        yield preview.Preview(VoiceConfig(url, preview.TOKEN)), gw, rec, synth


def test_plain_http_page_and_stream_with_optional_asr(provider):
    client, gw, asr, tts = provider

    async def run():
        async with TestClient(TestServer(preview.make_app(client))) as browser:
            page = await browser.get("/")
            content = await page.text()
            assert page.status == 200 and page.content_type == "text/html"
            assert "合成并播放" in content and "/*SAMPLES*/" not in content
            assert 'data-ms="0"' in content and 'data-ms="100"' in content
            assert "new WebSocket" not in content and "fetch('/synthesize'" in content
            assert page.headers["Cache-Control"] == "no-store"
            assert TOKEN not in content and "/voice/endpoint" not in content
            for check in [True, False]:
                response = await browser.post("/synthesize", json={"text": TEXT, "check": check})
                assert response.status == 200 and response.content_type == "application/x-ndjson"
                body = await response.text()
                assert TOKEN not in body and "/voice/endpoint" not in body
                events = list(map(json.loads, body.splitlines()))
                assert len(events) == 3 + check
                assert [base64.b64decode(x["pcm"]) for x in events[:2]] == [AUDIO, AUDIO]
                assert 0 <= events[0]["at_ms"] <= events[1]["at_ms"] <= events[2]["total_ms"] + 0.5
                assert events[2]["samples"] == 3200
                assert 0 <= events[2]["play_ms"] <= events[2]["total_ms"]
                if check:
                    assert events[3] == {"asr": "句子1", "lid": "yue"}
        assert len(asr.audio) == 1 and asr.audio[0].tobytes() == AUDIO * 2
        assert tts.texts == [TEXT, TEXT] and gw.calls == [True]
        for remote in (client.asr, client.tts):
            assert remote.transport.loop.is_closed()

    asyncio.run(run())


def test_offline_export_contains_real_wav_and_escapes_recognizer(provider, tmp_path, monkeypatch):
    client, gw, asr, _ = provider
    monkeypatch.setattr(preview, "SAMPLES", (("日常", "问候", TEXT),))
    monkeypatch.setattr(asr, "transcribe", lambda pcm: Transcript("</script><script>alert(1)</script>"))

    path = tmp_path / "offline.html"
    asyncio.run(preview.export(client, path))
    content = path.read_text()
    assert gw.calls == [True] and TOKEN not in content
    assert "</script><script>alert" not in content and "\\u003c/script>" in content
    items = json.loads(re.search('<script id="samples" type="application/json">(.+)</script>', content)[1])
    assert [n for _, n in items[0]["packets"]] == [1600, 1600]
    audio = re.search('src="data:audio/wav;base64,([^"]+)"', content)[1]
    with wave.open(io.BytesIO(base64.b64decode(audio))) as wav:
        assert wav.getparams()[:4] == (1, 2, 16000, 3200)
        assert wav.readframes(3200) == AUDIO * 2


def test_preview_sends_small_first_packet_before_next_packet(provider):
    client, _, _, tts = provider
    tts.release.clear()

    def generate(text):
        yield AUDIO[:980]  # 490 个采样点，约 31 ms
        assert tts.release.wait(3)
        yield AUDIO[980:]

    tts.stream = generate

    async def run():
        async with TestClient(TestServer(preview.make_app(client))) as browser:
            response = await browser.post("/synthesize", json={"text": TEXT})
            try:
                first = json.loads(await asyncio.wait_for(response.content.readline(), 2))
                assert base64.b64decode(first["pcm"]) == AUDIO[:980]
            finally:
                tts.release.set()
            second = json.loads(await response.content.readline())
            assert base64.b64decode(second["pcm"]) == AUDIO[980:]
            assert second["at_ms"] >= first["at_ms"]
            assert json.loads(await response.content.readline())["samples"] == 1600

    asyncio.run(run())


def test_local_relay_rejects_other_origins_and_invalid_text(provider):
    client, _, rec, tts = provider

    async def run():
        async with TestClient(TestServer(preview.make_app(client))) as browser:
            for headers in ({"Origin": "https://example.com"}, {"Host": "evil.example"}):
                response = await browser.post("/synthesize", json={"text": TEXT}, headers=headers)
                assert response.status == 403
            assert (await browser.post("/synthesize", data=TEXT)).status == 415
            for body in (
                [],
                {"text": "。"},
                {"text": "字" * 301},
                {"text": TEXT, "url": "https://example.com"},
            ):
                assert (await browser.post("/synthesize", json=body)).status == 400
            assert (await browser.get("/cnb-asr-service-endpoint-and-token.env")).status == 404
            assert not tts.texts and not rec.audio

    asyncio.run(run())


def test_cancel_stream_on_disconnect_and_release_busy_slot(provider, monkeypatch):
    client, *_ = provider

    async def run():
        cancelled, waiting = asyncio.Event(), asyncio.Event()

        async def speak(text, *, on_audio):
            waiting.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        monkeypatch.setattr(client.tts, "synthesize_async", speak)
        async with TestClient(TestServer(preview.make_app(client))) as browser:
            response = await browser.post("/synthesize", json={"text": TEXT})
            await asyncio.wait_for(waiting.wait(), 2)
            assert (await browser.post("/synthesize", json={"text": TEXT})).status == 409
            response.close()
            await asyncio.wait_for(cancelled.wait(), 2)

    asyncio.run(run())


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (RemoteError("HTTP 401"), "auth"),
        (RemoteError(TOKEN), "rejected"),
        (RemoteUnavailable(TOKEN), "unavailable"),
    ],
)
def test_synthesis_errors_are_safe(provider, monkeypatch, failure, expected):
    client, *_ = provider

    async def fail(*args, **kwargs):
        raise failure

    async def run():
        monkeypatch.setattr(client.tts, "synthesize_async", fail)
        async with TestClient(TestServer(preview.make_app(client))) as browser:
            response = await browser.post("/synthesize", json={"text": TEXT})
            assert json.loads(await response.text()) == {"error": expected}

    asyncio.run(run())
