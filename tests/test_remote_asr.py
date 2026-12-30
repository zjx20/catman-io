"""在本机回环跑真实远端协议，显式控制语音帧、服务端放行和回合取消。"""

import time
from contextlib import contextmanager

import numpy as np
import pytest
from aiohttp import web

from catman_io.api import ApiServer
from catman_io.asr import create_recognizer
from catman_io.asr.protocol import MAX_PREVIEWS, MODEL, TOKEN_ENV
from catman_io.asr.remote import RemoteError, RemoteRecognizer
from catman_io.asr.server import make_app
from catman_io.audio.frames import FRAME_SAMPLES
from catman_io.config import Config, ConfigError, RemoteAsrConfig
from catman_io.dialog import ReplyDone, ReplyStarted, State, TranscriptEmpty, TurnFailed
from catman_io.journal import build_record
from catman_io.pipeline import VoicePipeline
from catman_io.tts.speaker import ListOutput, Speaker
from tests.test_asr_server import TOKEN, Model
from tests.test_pipeline import CountingResponder


def until(condition):
    deadline = time.monotonic() + 3
    while not condition():
        assert time.monotonic() < deadline, "timed out waiting for client"
        time.sleep(0.003)


@contextmanager
def service(app):
    server = ApiServer(app, "127.0.0.1", 0)
    server.start()
    try:
        cfg = Config()
        cfg.asr.backend = "remote"
        port = server._runner.addresses[0][1]
        cfg.asr.remote.url = f"http://127.0.0.1:{port}/v1/asr"
        cfg.dialog.followup_seconds = 0
        cfg.dialog.earcons = False
        yield cfg
    finally:
        server.stop()


@pytest.fixture
def endpoint(monkeypatch):
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    model = Model()
    with service(make_app(model, TOKEN)) as cfg:
        try:
            yield cfg, model
        finally:
            model.release.set()


class Detector:
    last_scores = {}
    stream_time = 0

    def process_with_vad(self, frame, vad, *, gate_threshold):
        return [], float(frame[0] > 0)


def frames(pipe, value, count=1):
    for _ in range(count):
        pipe._step(np.full(FRAME_SAMPLES, value, dtype=np.int16))


def wake(pipe):
    pipe.wake_now()
    frames(pipe, 31999)


@contextmanager
def pipeline(cfg):
    pipe = VoicePipeline(
        cfg,
        frames=[],
        detector=Detector(),
        vad=None,
        speaker=Speaker(ListOutput()),
        responder=CountingResponder(),
        asr=create_recognizer(cfg),
    )
    pipe._worker.start()
    try:
        wake(pipe)
        yield pipe
    finally:
        pipe._shutdown()


def completed(pipe):
    assert isinstance(pipe.events.get(timeout=3), ReplyStarted)
    assert isinstance(pipe.events.get(timeout=3), ReplyDone)
    return pipe.dialog.turn


def test_preview_is_invisible_until_endpoint_and_excludes_noise(endpoint):
    cfg, model = endpoint
    with pipeline(cfg) as pipe:
        frames(pipe, 99, 2)
        frames(pipe, 0, 8)
        assert pipe.remote.current is None
        frames(pipe, 1, 4)
        frames(pipe, 0, 2)
        assert not pipe.dialog.endpointer.ready_for_preview(200)
        assert not model.audio
        frames(pipe, 0)
        until(lambda: pipe.remote.current.ready)
        assert not pipe.responder.turns and not pipe.last_text
        assert not pipe.dialog.turn.info and pipe.dialog.state == State.LISTENING
        frames(pipe, 0, 4)
        assert not pipe.responder.turns and pipe.dialog.state == State.LISTENING
        frames(pipe, 0)
        turn = completed(pipe)
        assert pipe.responder.turns == ["句子1"]
        assert len(model.audio) == 1 and np.array_equal(model.audio[0], turn.audio)
        assert set(np.unique(model.audio[0])) == {0, 1}
        rec = build_record(turn, "ok")
        assert rec["asr_lang"] == "yue" and rec["asr_backend"] == f"remote:{MODEL}"
        assert rec["remote_asr"] == {
            "previews": 1,
            "reused": True,
            "ready_at_endpoint": True,
            "model": MODEL,
            "inference_ms": 50.0,
            "fallback": False,
        }


def test_endpoint_waits_for_same_inflight_preview(endpoint):
    cfg, model = endpoint
    model.release.clear()
    with pipeline(cfg) as pipe:
        frames(pipe, 11, 5)
        frames(pipe, 0, 3)
        assert model.started.wait(3)
        frames(pipe, 0, 5)
        assert pipe.dialog.state == State.THINKING and not pipe.events.qsize()
        model.release.set()
        stats = completed(pipe).info["remote_asr"]
        assert stats["reused"] and not stats["ready_at_endpoint"] and len(model.audio) == 1


@pytest.mark.parametrize("restart", [False, True])
def test_resumed_speech_and_same_turn_rewake_discard_stale_results(endpoint, restart):
    cfg, model = endpoint
    with pipeline(cfg) as pipe:
        turn = pipe.dialog.turn
        frames(pipe, 11, 5)
        frames(pipe, 0, 3)
        until(lambda: pipe.remote.current.ready)
        if restart:
            wake(pipe)
            assert pipe.dialog.turn is turn and pipe.remote.current is None
        frames(pipe, 22, 5)
        frames(pipe, 0, 8)
        assert completed(pipe) is turn
        assert pipe.responder.turns == ["句子2"] and len(model.audio) == 2
        assert np.array_equal(turn.audio, model.audio[1])
        if restart:
            assert len(model.audio[0]) == len(model.audio[1]) and 11 not in turn.audio
        else:
            assert turn.audio[::FRAME_SAMPLES].tolist() == [11] * 5 + [0] * 3 + [22] * 5 + [0] * 2


def test_cancel_releases_worker_before_slow_server_finishes(endpoint):
    cfg, model = endpoint
    model.release.clear()
    with pipeline(cfg) as pipe:
        turn = pipe.dialog.turn
        frames(pipe, 10, 4)
        frames(pipe, 0, 8)
        assert model.started.wait(3)
        pipe.stop_speaking()
        frames(pipe, 0)
        until(lambda: pipe.turns_done == 1)
        assert turn.cancelled.is_set() and pipe.remote.current is None
        model.release.set()
    assert not pipe.responder.turns and not pipe.last_text and "asr_text" not in turn.info


def test_long_tail_preview_cap_and_final_frame_on_forced_cut(endpoint):
    cfg, model = endpoint
    cfg.vad.tail_pad_ms = 320
    cfg.vad.max_utterance_ms = 28 * 80
    with pipeline(cfg) as pipe:
        for n in range(3):
            frames(pipe, n + 1, 4)
            frames(pipe, 0, 3)
            assert not pipe.dialog.endpointer.ready_for_preview(200)
            frames(pipe, 0)
            if n < MAX_PREVIEWS:
                until(lambda n=n: len(model.audio) == n + 1)
        frames(pipe, 42, 4)
        turn = completed(pipe)
        assert turn.forced_end and len(model.audio) == MAX_PREVIEWS + 1
        assert np.array_equal(model.audio[-1], turn.audio) and turn.audio[-1] == 42
        assert not turn.info["remote_asr"]["reused"]


def test_preview_off_and_reprompt_start_fresh_stream(endpoint):
    cfg, model = endpoint
    cfg.asr.remote.early_ms = 0
    real = model.transcribe

    def empty_once(audio):
        tr = real(audio)
        if len(model.audio) == 1:
            tr.text = ""
        return tr

    model.transcribe = empty_once
    with pipeline(cfg) as pipe:
        frames(pipe, 8, 5)
        frames(pipe, 0, 8)
        event = pipe.events.get(timeout=3)
        assert isinstance(event, TranscriptEmpty)
        pipe.events.put(event)
        frames(pipe, 7, 5)
        frames(pipe, 0, 8)
        turn = completed(pipe)
        assert turn.reprompted and turn.info["remote_asr"]["previews"] == 0
        assert len(model.audio) == 2 and 8 not in model.audio[-1] and pipe.responder.turns == ["句子2"]


def test_stream_drop_only_resends_the_final_audio_once(monkeypatch):
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    posts = []

    async def drop(req):
        ws = web.WebSocketResponse()
        await ws.prepare(req)
        await ws.receive()
        await ws.close()
        return ws

    async def recover(req):
        posts.append(await req.read())
        return web.json_response(
            {
                "op": "result",
                "text": "整句",
                "language": "yue",
                "model": MODEL,
                "samples": len(posts[0]) // 2,
                "inference_ms": 1,
            }
        )

    app = web.Application()
    app.router.add_get("/v1/asr", drop)
    app.router.add_post("/v1/asr", recover)
    with service(app) as cfg, pipeline(cfg) as pipe:
        frames(pipe, 2, 5)
        frames(pipe, 0, 3)
        until(lambda: pipe.remote.current.fallback)
        assert not posts
        frames(pipe, 3, 4)
        frames(pipe, 0, 8)
        turn = completed(pipe)
        assert posts == [turn.audio.tobytes()] and pipe.responder.turns == ["整句"]
        assert turn.info["remote_asr"]["fallback"]


def test_bad_auth_never_logs_token_or_falls_back(endpoint, monkeypatch):
    cfg, model = endpoint
    monkeypatch.setenv(TOKEN_ENV, TOKEN + "-wrong")
    with pipeline(cfg) as pipe:
        frames(pipe, 8, 5)
        frames(pipe, 0, 8)
        event = pipe.events.get(timeout=3)
        assert isinstance(event, TurnFailed)
        error = pipe.dialog.turn.info["error"]
        assert "401" in error and TOKEN not in error and not pipe.remote.current.fallback
        assert not pipe.responder.turns and not model.audio


def test_transcribe_http_cli_and_timeout(endpoint, tmp_path, capsys):
    from catman_io.cli import main

    cfg, model = endpoint
    file = tmp_path / "local.yaml"
    file.write_text(f"asr:\n  remote:\n    url: {cfg.asr.remote.url}\n")
    assert (
        main(["asr", "-c", str(file), "--backend", "remote", "tests/data/negative_weather_wanlung.wav"]) == 0
    )
    assert "lang yue" in capsys.readouterr().out
    model.release.clear()
    cfg.asr.remote.timeout = 0.1
    with pytest.raises(RemoteError, match="timeout|Timeout"):
        create_recognizer(cfg).transcribe(np.ones(16000, dtype=np.int16))
    model.release.set()


def test_remote_config_only_reads_explicit_key(monkeypatch, tmp_path):
    cfg = Config.load("config.remote.yaml")
    assert cfg.asr.remote.early_ms == 200 and not cfg.live.enabled
    monkeypatch.delenv(TOKEN_ENV, raising=False)
    monkeypatch.delenv(TOKEN_ENV + "_FILE", raising=False)
    with pytest.raises(ConfigError, match=TOKEN_ENV):
        create_recognizer(cfg)
    token_file = tmp_path / "secret"
    token_file.write_text(TOKEN + "\n")
    monkeypatch.setenv(TOKEN_ENV + "_FILE", str(token_file))
    assert isinstance(create_recognizer(cfg), RemoteRecognizer)
    for invalid in ["http://example.org/", "https://user:pass@host/", "https://host/v1?key=value"]:
        with pytest.raises(ConfigError, match="url"):
            RemoteRecognizer(RemoteAsrConfig(url=invalid))
    for bad in ({"timeout": 0}, {"timeout": float("nan")}, {"early_ms": -1}, {"token_env": ""}):
        with pytest.raises(ConfigError):
            RemoteAsrConfig(**bad)


def test_60_second_limit_roundtrip_and_forced_last_frame(endpoint):
    cfg, model = endpoint
    with pipeline(cfg) as pipe:
        for n in range(1, 751):
            frames(pipe, n)
        turn = completed(pipe)
        assert turn.forced_end and len(turn.audio) == 960000 and turn.audio[-1] == 750
        assert not turn.info["remote_asr"]["fallback"]
        assert np.array_equal(model.audio[0], turn.audio)
        assert create_recognizer(cfg).transcribe(turn.audio).duration == 60.0
        assert np.array_equal(model.audio[1], turn.audio)


def test_resume_while_preview_inflight_and_late_arrival(endpoint):
    cfg, model = endpoint
    model.release.clear()
    with pipeline(cfg) as pipe:
        frames(pipe, 5, 4)
        frames(pipe, 0, 3)
        assert model.started.wait(3)
        frames(pipe, 7, 4)
        frames(pipe, 0, 8)
        assert not pipe.responder.turns
        model.release.set()
        turn = completed(pipe)
        assert len(model.audio) == 2 and np.array_equal(model.audio[-1], turn.audio)
        assert pipe.responder.turns == ["句子2"] and not turn.info["remote_asr"]["ready_at_endpoint"]


@pytest.mark.parametrize("alter", [{"samples": 1}, {"model": "other"}, {"language": "auto"}, {"error": "x"}])
def test_invalid_result_cannot_execute_or_trigger_retry(monkeypatch, alter):
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    app = web.Application()
    requests = []

    async def wrong(req):
        requests.append(req.method)
        ws = web.WebSocketResponse()
        await ws.prepare(req)
        while (msg := await ws.receive()).type == web.WSMsgType.BINARY:
            pass
        result = dict(
            op="result",
            language="yue",
            text="計時三秒",
            samples=msg.json()["samples"],
            model=MODEL,
            inference_ms=12.0,
        )
        await ws.send_json({**result, **alter})
        await ws.close()
        return ws

    app.router.add_route("*", "/v1/asr", wrong)
    with service(app) as cfg, pipeline(cfg) as pipe:
        frames(pipe, 3, 5)
        frames(pipe, 0, 8)
        assert isinstance(pipe.events.get(timeout=3), TurnFailed)
        assert requests == ["GET"] and not pipe.remote.current.fallback
        assert not pipe.responder.turns and not pipe.last_text


def test_no_redirect_of_audio_or_bearer(monkeypatch):
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    app = web.Application()
    arrived = []

    async def redirect(req):
        raise web.HTTPTemporaryRedirect(location="/other")

    async def other(req):
        arrived.append(req.method)
        return web.Response(status=403)

    app.router.add_route("*", "/v1/asr", redirect)
    app.router.add_route("*", "/other", other)
    with service(app) as cfg, pipeline(cfg) as pipe:
        with pytest.raises(RemoteError, match="307"):
            create_recognizer(cfg).transcribe(np.zeros(16000, dtype=np.int16))
        frames(pipe, 5, 4)
        frames(pipe, 0, 8)
        assert isinstance(pipe.events.get(timeout=3), TurnFailed) and not arrived
