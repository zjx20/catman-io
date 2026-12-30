"""远端故障时完整转交原声。真正的 ASR WebSocket、Live 会话和扬声器，模拟远端推理与模型事件。"""

import asyncio
import base64
import socket as net
from contextlib import contextmanager
from unittest.mock import Mock

import numpy as np
import pytest
from aiohttp import web

from catman_io.asr import Transcript, create_recognizer
from catman_io.asr.protocol import TOKEN_ENV
from catman_io.asr.server import make_app
from catman_io.audio.frames import FRAME_SAMPLES, SAMPLE_RATE
from catman_io.config import Config, ConfigError
from catman_io.dialog import ReplyStarted, State, TranscriptEmpty, TurnFailed
from catman_io.journal import build_record
from catman_io.pipeline import VoicePipeline
from catman_io.responder import build_responder
from catman_io.stream.gemini import LiveBusy
from catman_io.stream.session import UNAVAILABLE
from catman_io.tts.earcons import unavailable_audio
from catman_io.tts.speaker import ListOutput, Speaker
from tests.test_asr_server import TOKEN, Model
from tests.test_live import IDLE, FakeSocket, call, transcript
from tests.test_pipeline import FakeTTS
from tests.test_remote_asr import Detector, frames, service, until, wake


@pytest.fixture
def socket(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    sock = FakeSocket()
    sock.factory = Mock(return_value=sock)
    monkeypatch.setattr("catman_io.stream.gemini.GeminiSocket", sock.factory)
    return sock


def outage(status=503):
    app = web.Application()

    async def fail(request):
        return web.Response(status=status, text="private server response")

    app.router.add_route("*", "/v1/asr", fail)
    return app


@contextmanager
def pipeline(cfg, *, enabled=True):
    cfg.asr.remote.fallback_to_live = enabled
    cfg.vad.followup_guard_ms = 0
    cfg.live.progress_after = 0
    speaker = Speaker(ListOutput(), volume=1)
    pipe = VoicePipeline(
        cfg,
        frames=[],
        detector=Detector(),
        vad=None,
        speaker=speaker,
        responder=build_responder(cfg, speaker=speaker),
        asr=create_recognizer(cfg),
        tts=FakeTTS() if cfg.tts.backend != "none" else None,
    )
    pipe._worker.start()
    try:
        wake(pipe)
        yield pipe
    finally:
        pipe._shutdown()
        assert not pipe._worker.is_alive()


def utterance(pipe, value=11):
    frames(pipe, value, 5)
    turn = pipe.dialog.turn
    frames(pipe, 0, 8)
    assert pipe.dialog.state == State.THINKING
    return turn


def finish(pipe, *, speaking=True):
    until(lambda: pipe.events.qsize() >= (2 if speaking else 1))
    expected = pipe.turns_done + 1
    frames(pipe, 0)
    until(lambda: pipe.turns_done == expected)


def test_drop_during_preview_waits_for_final_audio_and_runs_one_action(socket):
    app = web.Application()
    requests = []

    async def drop(req):
        requests.append(req.method)
        ws = web.WebSocketResponse()
        await ws.prepare(req)
        await ws.receive()
        await ws.close()
        return ws

    app.router.add_route("*", "/v1/asr", drop)
    socket.events.extend([*transcript("幫我計五分鐘"), call(duration=300), call(duration=300)])
    with service(app) as cfg, pipeline(cfg) as pipe:
        frames(pipe, 11, 5)
        frames(pipe, 0, 3)
        until(lambda: pipe.remote.current._result.done())
        socket.factory.assert_not_called()
        turn = utterance(pipe, 22)
        finish(pipe)
        assert requests == ["GET"] and turn.status == "ok"
        assert turn.audio[::FRAME_SAMPLES].tolist() == [11] * 5 + [0] * 3 + [22] * 5 + [0] * 2
        assert b"".join(socket.inputs) == turn.audio.tobytes()
        assert [e["event_type"] for e in socket.sent] == [
            "input.audio.activity_start",
            "input.audio.activity_end",
            "function_result",
        ]
        assert [t.seconds for t in pipe.responder.ctx.timers.pending()] == [300]
        assert pipe.tts.texts == ["好，五分鐘後叫你。"]
        row = build_record(turn, turn.status)
        assert row["asr_backend"] == cfg.live.model and row["tier"] == "live"
        assert row["asr_raw"] == "幫我計五分鐘" and "error" not in row
        assert row["live_fallback"] == "asr_unavailable" and row["remote_asr"]["error"]
        assert not row["remote_asr"]["fallback"] and row["remote_asr"]["wait_ms"] >= 0


def test_refused_asr_connection_to_real_live_client_on_loopback(monkeypatch, tmp_path):
    """本机模拟 Gemini 4 Live 服务，走真实鉴权头、Bidi 握手、音频编码、转写和回复。"""
    from catman_io.stream import gemini

    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    monkeypatch.setenv("GEMINI_API_KEY", "test-live-only")
    monkeypatch.setattr(gemini, "websocket_proxy", lambda _: None)
    app = web.Application()
    audio = bytearray()
    starts = []

    async def live(request):
        assert request.headers["x-goog-api-key"] == "test-live-only"
        assert "Authorization" not in request.headers
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        setup = (await ws.receive_json())["setup"]
        assert setup["model"] == "models/gemini-4-live" and setup["tools"]
        await ws.send_json({"setupComplete": {}})
        starts.append(await ws.receive_json())
        while "activityEnd" not in (msg := (await ws.receive_json())["realtimeInput"]):
            assert msg["audio"]["mimeType"] == "audio/pcm;rate=16000"
            audio.extend(base64.b64decode(msg["audio"]["data"]))
        await ws.send_json({"serverContent": {"inputTranscription": {"text": "你好呀"}}})
        await ws.send_json({"serverContent": {"outputTranscription": {"text": "早晨！"}}})
        await ws.send_json({"serverContent": {"turnComplete": True}})
        await ws.receive()
        return ws

    app.router.add_get("/bidi", live)
    # 保留一个没有监听的回环端口，模拟 SSH 隧道掉线。
    with net.socket() as refused, service(app) as cfg:
        refused.bind(("127.0.0.1", 0))
        monkeypatch.setattr(
            gemini, "BIDI_ENDPOINT", cfg.asr.remote.url.replace("http:", "ws:").replace("/v1/asr", "/bidi")
        )
        cfg.asr.remote.url = f"http://127.0.0.1:{refused.getsockname()[1]}/v1/asr"
        cfg.data_dir = str(tmp_path)
        with pipeline(cfg) as pipe:
            turn = utterance(pipe)
            finish(pipe)
            assert turn.status == "ok" and turn.info["asr_text"] == "你好呀"
            assert pipe.tts.texts == ["早晨！"] and turn.info["live_fallback"] == "asr_unavailable"
            assert starts == [{"realtimeInput": {"activityStart": {}}}]
            assert audio == turn.audio.tobytes()


def test_timeout_discards_late_remote_result(socket):
    model = Model()
    model.release.clear()
    socket.events.extend([*transcript("幫我計五分鐘"), call(duration=300)])
    with service(make_app(model, TOKEN)) as cfg:
        cfg.asr.remote.timeout = 0.15
        try:
            with pipeline(cfg) as pipe:
                turn = utterance(pipe)
                assert model.started.wait(2)
                finish(pipe)
                model.release.set()
                assert turn.status == "ok" and "timeout" in turn.info["remote_asr"]["error"].lower()
                assert len(socket.created) == 1 and pipe.last_text == "幫我計五分鐘"
                assert len(pipe.responder.ctx.timers.pending()) == 1
                assert pipe.events.empty()
        finally:
            model.release.set()


@pytest.mark.parametrize("cause", [408, 429, 502, 503, 504])
def test_unavailable_http_switches_to_live_with_no_local_intent(cause, socket):
    socket.events.extend([*transcript("你好"), *transcript("你好呀！", "model"), IDLE])
    with service(outage(cause)) as cfg, pipeline(cfg) as pipe:
        pipe.responder.respond = Mock(side_effect=AssertionError("unexpected routing"))
        turn = utterance(pipe)
        finish(pipe)
        assert turn.status == "ok" and pipe.tts.texts == ["你好呀！"]
        assert str(cause) in turn.info["remote_asr"]["error"]
        assert "private server response" not in str(turn.info)
        pipe.responder.respond.assert_not_called()


def test_live_followup_uses_same_session_and_new_wake_recovers_asr(socket):
    model = Model()
    model.transcribe = Mock(side_effect=[RuntimeError("private"), Transcript("而家幾點", language="yue")])
    socket.events.extend(
        [*transcript("幫我計時"), call(), *transcript("三分钟"), call(duration=180, spoken_language="zh")]
    )
    with service(make_app(model, TOKEN)) as cfg, pipeline(cfg) as pipe:
        cfg.dialog.followup_seconds = 6
        first = utterance(pipe)
        finish(pipe)
        assert pipe.dialog.state == State.FOLLOWUP and first.info["ask"] == "duration"
        assert not pipe.responder.ctx.timers.pending()
        second = utterance(pipe, 22)
        finish(pipe)
        assert second.info["live_fallback"] == "followup" and "remote_asr" not in second.info
        assert [t.seconds for t in pipe.responder.ctx.timers.pending()] == [180]
        assert model.transcribe.call_count == 1 and len(socket.created) == 1
        assert b"".join(socket.inputs) == first.audio.tobytes() + second.audio.tobytes()
        wake(pipe)
        third = utterance(pipe, 33)
        finish(pipe)
        assert socket.closed.is_set() and model.transcribe.call_count == 2
        assert third.info["asr_text"] == "而家幾點" and "live_fallback" not in third.info
        assert len(socket.created) == 1


@pytest.mark.parametrize("cause", ["connection", "timeout", "key", "quota", "interrupted"])
def test_double_failure_plays_bundled_prompt_once_even_offline(cause, socket, caplog):
    if cause == "connection":
        socket.failure = OSError("secret address")
    if cause == "key":
        socket.factory.side_effect = ConfigError("secret address")
    if cause == "quota":
        socket.failure = LiveBusy("5")
    if cause == "interrupted":
        socket.events.append({"event_type": "output.interrupted"})
    with service(outage()) as cfg, pipeline(cfg) as pipe:
        cfg.live.response_timeout = 0.1
        turn = utterance(pipe)
        until(lambda: pipe.events.qsize() >= 2)
        start, failed = pipe.events.get(), pipe.events.get()
        assert isinstance(start, ReplyStarted) and isinstance(failed, TurnFailed) and failed.announced
        pipe.events.put(start)
        pipe.events.put(failed)
        cfg.dialog.earcons = True
        finish(pipe)
        assert pipe.dialog.state == State.IDLE and turn.status == "error"
        assert turn.info["reply_text"] == UNAVAILABLE and turn.info["reply_source"] == "offline_error"
        assert turn.info["error"] and "secret address" not in str(turn.info) + caplog.text
        assert not pipe.tts.texts and not pipe.responder.ctx.timers.pending()
        assert pipe.speaker.wait(1)
        audio = pipe.speaker.output.audio
        assert np.array_equal(audio, unavailable_audio())
        assert audio.dtype == np.int16 and audio.size > SAMPLE_RATE and audio.max() > 1000


@pytest.mark.parametrize("remote", [True, False])
def test_cancel_while_waiting_sends_no_error_audio(remote, socket):
    model = Model()
    model.release.clear()
    with service(make_app(model, TOKEN) if remote else outage()) as cfg:
        try:
            with pipeline(cfg) as pipe:
                turn = utterance(pipe)
                if remote:
                    assert model.started.wait(2)
                else:
                    until(lambda: any(e["event_type"] == "input.audio.activity_end" for e in socket.sent))
                pipe.stop_speaking()
                frames(pipe, 0)
                until(lambda: pipe.turns_done == 1)
                assert turn.status == "cancelled" and pipe.dialog.state == State.IDLE
                assert not pipe.speaker.output.chunks and pipe.events.empty() and not pipe.tts.texts
                if remote:
                    socket.factory.assert_not_called()
                else:
                    assert socket.closed.wait(1)
        finally:
            model.release.set()


@pytest.mark.parametrize("scenario", ["healthy", "empty", "zh", "auth", "disabled"])
def test_never_opens_live_on_normal_response_bad_auth_or_disabled(scenario, socket):
    model = Model()
    text = "" if scenario == "empty" else "幫我計五分鐘"
    model.transcribe = Mock(return_value=Transcript(text, language="zh" if scenario == "zh" else "yue"))
    app = (
        outage(401) if scenario == "auth" else outage() if scenario == "disabled" else make_app(model, TOKEN)
    )
    with service(app) as cfg, pipeline(cfg, enabled=scenario != "disabled") as pipe:
        turn = utterance(pipe)
        if scenario == "empty":
            assert isinstance(pipe.events.get(timeout=2), TranscriptEmpty)
        elif scenario in ("auth", "disabled"):
            assert isinstance(pipe.events.get(timeout=2), TurnFailed)
        else:
            finish(pipe)
            assert turn.status == "ok"
            assert bool(pipe.responder.ctx.timers.pending()) == (scenario == "healthy")
        assert "live_fallback" not in turn.info
        socket.factory.assert_not_called()


def test_no_tts_suppresses_offline_voice(socket):
    socket.failure = OSError()
    with service(outage()) as cfg:
        cfg.tts.backend = "none"
        with pipeline(cfg) as pipe:
            turn = utterance(pipe)
            finish(pipe, speaking=False)
            assert turn.status == "error" and turn.info["reply_text"] == UNAVAILABLE
            assert not pipe.speaker.output.chunks


def test_live_drops_mid_reply_plays_error_after_the_spoken_part(socket):
    with service(outage()) as cfg, pipeline(cfg) as pipe:
        turn = pipe.dialog.turn

        async def drop():
            while not turn.info.get("reply_text"):
                await asyncio.sleep(0.005)
            raise OSError("dropped")

        socket.events.extend([*transcript("有咩好介紹？"), *transcript("等我諗吓。", "model"), drop])
        utterance(pipe)
        finish(pipe)
        assert turn.status == "error" and turn.info["reply_text"] == "等我諗吓。" + UNAVAILABLE
        assert pipe.tts.texts == ["等我諗吓。"]
        assert np.array_equal(pipe.speaker.output.audio[4800:], unavailable_audio())


def test_live_drops_after_committed_tool_speaks_confirmed_result_once(socket):
    socket.events.extend([*transcript("計五分鐘，同埋報時。"), call(duration=300, more=True), OSError()])
    with service(outage()) as cfg, pipeline(cfg) as pipe:
        turn = utterance(pipe)
        finish(pipe)
        assert turn.status == "error" and len(socket.created) == 1
        assert [t.seconds for t in pipe.responder.ctx.timers.pending()] == [300]
        assert turn.info["reply_text"].count("五分鐘") == 1 and "未確認" in turn.info["reply_text"]
        assert UNAVAILABLE not in turn.info["reply_text"]


def test_asr_failure_during_reprompt_discards_stale_empty_result(socket):
    model = Model()
    model.transcribe = Mock(side_effect=[Transcript("", language="zh"), OSError()])
    socket.events.extend([*transcript("你好"), *transcript("早晨。", "model"), IDLE])
    with service(make_app(model, TOKEN)) as cfg, pipeline(cfg) as pipe:
        turn = utterance(pipe, 12)
        until(lambda: not pipe.events.empty())
        assert utterance(pipe, 23) is turn
        finish(pipe)
        assert turn.reprompted and turn.status == "ok"
        assert (
            turn.info["asr_text"] == "你好" and "asr_lang" not in turn.info and "asr_seconds" not in turn.info
        )
        assert b"".join(socket.inputs) == turn.audio.tobytes() and 12 not in turn.audio


def test_60_seconds_of_original_audio_sent_in_frames_once(socket):
    socket.events.extend([*transcript("你好"), *transcript("早晨。", "model"), IDLE])
    with service(outage()) as cfg, pipeline(cfg) as pipe:
        turn = pipe.dialog.turn
        for n in range(1, 751):
            frames(pipe, n)
        finish(pipe)
        assert turn.forced_end and turn.status == "ok"
        assert len(socket.inputs) == 750 and all(len(p) == FRAME_SAMPLES * 2 for p in socket.inputs)
        assert b"".join(socket.inputs) == turn.audio.tobytes() and turn.audio[-1] == 750


def test_config_is_explicit_and_direct_live_takes_precedence():
    cfg = Config()
    cfg.asr.backend = "remote"
    assert not cfg.live_fallback_enabled
    cfg = Config.load("config.remote.yaml")
    assert cfg.live_fallback_enabled and not cfg.live.enabled
    cfg.live.enabled = True
    assert not cfg.live_fallback_enabled
    cfg.live.enabled = False
    cfg.asr.backend = "none"
    assert not cfg.live_fallback_enabled


@pytest.mark.parametrize(
    "cause", ["discovery", "direct", "fixed", "fixed_success", "fixed_auth", "auth", "malformed"]
)
def test_discovery_and_live_fallback_order(cause, socket):
    from tests.test_remote_connection import gateway

    socket.events.extend([*transcript("幫我計五分鐘"), call(duration=300)])
    with service(outage()) as direct, gateway() as (gw, cfg):
        gw.url = direct.asr.remote.url
        if cause.startswith("fixed") or cause in ("auth", "malformed"):
            cfg.asr.remote.fallback_url = cfg.asr.remote.discovery_url.replace("/asr/endpoint", "/explicit")
            gw.post_status = {"fixed": 503, "fixed_auth": 401}.get(cause, 200)
        if cause == "auth":
            gw.status = 401
        if cause == "malformed":
            gw.override = {"model": "unexpected"}
        if cause == "discovery":
            gw.status = 503
        with pipeline(cfg) as pipe:
            turn = utterance(pipe)
            if cause in ("auth", "fixed_auth", "malformed"):
                finish(pipe, speaking=False)
                assert turn.status == "error"
                if cause.endswith("auth"):
                    assert "401" in turn.info["error"]
                socket.factory.assert_not_called()
            elif cause == "fixed_success":
                finish(pipe)
                assert turn.info["asr_text"] == "固定入口" and "live_fallback" not in turn.info
                socket.factory.assert_not_called()
            else:
                finish(pipe)
                assert turn.info["live_fallback"] == "asr_unavailable"
                assert b"".join(socket.inputs) == turn.audio.tobytes()
                assert [t.seconds for t in pipe.responder.ctx.timers.pending()] == [300]
            expected = [("/explicit", turn.audio.tobytes())] if cause.startswith("fixed") else []
            assert gw.posts == expected
