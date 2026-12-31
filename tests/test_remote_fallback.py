"""远端故障与规则落空时转交原声。真实的 ASR WebSocket、Live 会话和扬声器，模拟推理与模型事件。"""

import asyncio
import base64
import datetime as dt
import socket as net
import threading
from contextlib import contextmanager
from unittest.mock import Mock

import numpy as np
import pytest
from aiohttp import web

from catman_io.actions import ActionResult
from catman_io.asr import Transcript, create_recognizer
from catman_io.asr.protocol import TOKEN_ENV
from catman_io.asr.server import make_app
from catman_io.audio.frames import FRAME_SAMPLES, SAMPLE_RATE
from catman_io.config import Config, ConfigError
from catman_io.dialog import ReplyStarted, State, TranscriptEmpty, TurnFailed
from catman_io.journal import build_record
from catman_io.pipeline import VoicePipeline, _prewarm
from catman_io.responder import build_responder
from catman_io.stream.gemini import LiveBusy
from catman_io.stream.session import UNAVAILABLE
from catman_io.tts.earcons import unavailable_audio
from catman_io.tts.speaker import ListOutput, Speaker
from catman_io.voice import RemoteUnavailable
from tests.test_asr_server import TOKEN, Model
from tests.test_live import IDLE, FakeSocket, call, speech, transcript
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
    # 混合模式先收到 LiveStarted。要等应答任务也结束，才能在同一帧处理播报和跟进。
    until(lambda: not pipe._worker_busy and pipe.events.qsize() >= (2 if speaking else 1))
    expected = pipe.turns_done + 1
    frames(pipe, 0)
    until(lambda: pipe.turns_done == expected)


def approve_live_timer(pipe, socket):
    assert not pipe.responder.ctx.timers.pending()
    socket.events.extend([*transcript("確認"), call("confirm_action", accept=True)])
    answer = utterance(pipe, 44)
    finish(pipe)
    assert answer.info["live_fallback"] == "followup" and answer.info["confirmation"] == "confirmed"
    return answer


def test_hybrid_local_rule_and_mandarin_slot_answer_skip_all_llms(socket):
    model = Model()
    model.transcribe = Mock(
        side_effect=[Transcript("set個timer"), Transcript("三分钟", language="zh"), Transcript("確認")]
    )
    with service(make_app(model, TOKEN)) as cfg:
        cfg.asr.remote.live_on_miss = True
        cfg.intent.llm.enabled = cfg.brain.llm.enabled = True
        with pipeline(cfg) as pipe:
            assert not pipe.responder.brain and not pipe.responder.router.llm
            first = utterance(pipe)
            finish(pipe)
            assert first.info["ask"] == "duration" and first.info["tier"] == "rule"
            second = utterance(pipe, 22)
            finish(pipe)
            assert second.info["tier"] == "followup" and second.info["confirmation"] == "pending"
            assert not pipe.responder.ctx.timers.pending()
            third = utterance(pipe, 33)
            finish(pipe)
            assert third.info["action_ok"] and third.info["confirmation"] == "confirmed"
            assert [t.seconds for t in pipe.responder.ctx.timers.pending()] == [180]
            assert model.transcribe.call_count == 3 and pipe.dialog.state == State.IDLE
            socket.factory.assert_not_called()


def test_hybrid_clock_reads_device_time_without_live(socket):
    model = Model()
    model.transcribe = Mock(return_value=Transcript("请问依家几多点钟啊？", language="yue"))
    with service(make_app(model, TOKEN)) as cfg:
        cfg.asr.remote.live_on_miss = True
        with pipeline(cfg) as pipe:
            pipe.responder.ctx.now = lambda: dt.datetime(2026, 9, 10, 14, 5)
            turn = utterance(pipe)
            finish(pipe)
            assert turn.info["tier"] == "rule" and turn.info["intent"] == "time.now"
            assert turn.info["action"] == "builtin.time" and "live_fallback" not in turn.info
            assert pipe.tts.texts == ["而家下晝兩點零五分。"]
            socket.factory.assert_not_called()


def test_asr_outage_during_confirmation_cannot_authorize_via_live(socket, monkeypatch):
    model = Model()
    model.transcribe = Mock(return_value=Transcript("幫我計五分鐘"))
    with service(make_app(model, TOKEN)) as cfg, pipeline(cfg) as pipe:
        utterance(pipe)
        finish(pipe)
        assert pipe.responder.confirmation is not None
        stream = Mock()
        stream.result.side_effect = RemoteUnavailable("ASR unavailable")
        stream.stats.return_value = {}
        monkeypatch.setattr(pipe.remote, "seal", lambda pcm: stream)
        socket.events.extend([*transcript("確認"), call("confirm_action", accept=True)])
        t = utterance(pipe, 22)
        finish(pipe)
        assert t.info["live_fallback"] == "asr_unavailable" and t.info["confirmation"] == "invalid"
        assert not pipe.responder.confirmation and not pipe.responder.ctx.timers.pending()


@pytest.mark.parametrize("case", ["mute", "empty_audio", "write_failed", "timeout"])
def test_no_confirmation_window_if_playback_failed(socket, monkeypatch, case):
    model = Model()
    model.transcribe = Mock(return_value=Transcript("幫我計五分鐘"))
    with service(make_app(model, TOKEN)) as cfg, pipeline(cfg) as pipe:
        if case == "mute":
            pipe.speaker.volume = 0
        elif case == "empty_audio":
            pipe.tts.synthesize = lambda _: np.zeros(0, dtype=np.int16)
        elif case == "write_failed":
            monkeypatch.setattr(pipe.speaker.output, "write", Mock(side_effect=OSError("device closed")))
        elif case == "timeout":
            monkeypatch.setattr(pipe.speaker, "wait", lambda timeout: False)
        t = utterance(pipe)
        finish(pipe)
        assert t.status == "error" and t.info["confirmation"] == "invalid"
        assert pipe.dialog.state == State.IDLE and not pipe.responder.confirmation
        assert not pipe.responder.ctx.timers.pending()
        socket.factory.assert_not_called()


@pytest.mark.parametrize("reason", ["timeout", "stop"])
def test_expired_confirmation_window_forgets_local_proposal(socket, reason):
    model = Model()
    model.transcribe = Mock(return_value=Transcript("幫我計五分鐘"))
    with service(make_app(model, TOKEN)) as cfg, pipeline(cfg) as pipe:
        utterance(pipe)
        finish(pipe)
        assert pipe.dialog.state == State.FOLLOWUP and pipe.responder.confirmation
        if reason == "stop":
            pipe.stop_speaking()
        else:
            pipe.dialog.t_state -= cfg.dialog.followup_question_seconds + 1
        frames(pipe, 0)
        assert pipe.dialog.state == State.IDLE and not pipe.responder.confirmation
        assert not pipe.responder.ctx.timers.pending()


def test_hybrid_waits_for_final_asr_then_streams_followup_and_resets_on_wake(socket):
    model = Model()
    model.transcribe = Mock(
        side_effect=[Transcript("计时五分钟", language="zh"), Transcript("而家幾點", language="yue")]
    )
    socket.events.extend(
        [
            *transcript("帮我计时五分钟"),
            speech("廣東話可以講「幫我計五分鐘」。"),
            *transcript("幫我計三分鐘"),
            call(duration=180),
        ]
    )
    with service(make_app(model, TOKEN)) as cfg:
        cfg.dialog.followup_seconds = 6
        cfg.asr.remote.live_on_miss = True
        with pipeline(cfg, enabled=False) as pipe:
            frames(pipe, 11, 5)
            frames(pipe, 0, 3)
            until(lambda: pipe.remote.current.ready)
            socket.factory.assert_not_called()
            first = pipe.dialog.turn
            frames(pipe, 0, 5)
            finish(pipe)
            assert first.info["live_fallback"] == "non_cantonese"
            assert first.info["remote_asr"]["language"] == "zh"
            assert first.info["intent"] == "teach" and not pipe.responder.ctx.timers.pending()
            assert first.info["asr_text"] == "帮我计时五分钟"
            assert not socket.created[0][2] and "计时五分钟" not in socket.created[0][0]
            assert b"".join(socket.inputs) == first.audio.tobytes()
            assert pipe.dialog.state == State.FOLLOWUP
            n = len(socket.inputs)
            frames(pipe, 22, 5)
            until(lambda: len(socket.inputs) > n)
            second = pipe.dialog.turn
            assert pipe.dialog.state == State.LISTENING and second.audio is None
            assert pipe.remote.current is None and model.transcribe.call_count == 1
            assert not pipe.responder.ctx.timers.pending()
            frames(pipe, 0, 8)
            finish(pipe)
            assert second.info["live_fallback"] == "followup" and "remote_asr" not in second.info
            assert b"".join(socket.inputs) == first.audio.tobytes() + second.audio.tobytes()
            approve_live_timer(pipe, socket)
            assert [t.seconds for t in pipe.responder.ctx.timers.pending()] == [180]
            assert len(socket.created) == 1 and model.transcribe.call_count == 1
            wake(pipe)
            third = utterance(pipe, 33)
            finish(pipe)
            assert socket.closed.is_set() and model.transcribe.call_count == 2
            assert third.info["tier"] == "rule" and third.info["intent"] == "time.now"
            assert len(socket.created) == 1 and pipe.dialog.live is None


@pytest.mark.parametrize("language", ["yue", "zh", "unknown"])
def test_hybrid_sends_audio_for_questions_even_without_outage_fallback(language, socket):
    model = Model()
    model.transcribe = Mock(return_value=Transcript("呢個世界有幾大", language=language))
    socket.events.extend([*transcript("地球有幾大"), speech("半徑大約六千四百公里。", "chat", "yue")])
    with service(make_app(model, TOKEN)) as cfg:
        cfg.asr.remote.live_on_miss = True
        with pipeline(cfg, enabled=False) as pipe:
            turn = utterance(pipe)
            finish(pipe)
            row = build_record(turn, turn.status)
            assert row["live_fallback"] == ("rule_miss" if language == "yue" else "non_cantonese")
            assert row["asr_raw"] == pipe.last_text == "地球有幾大"
            assert not row.get("route_flags") and "error" not in row
            assert row["remote_asr"]["wait_ms"] >= 0 and row["reply_source"] == "live_tool"
            assert pipe.tts.texts == ["半徑大約六千四百公里。"]
            assert b"".join(socket.inputs) == turn.audio.tobytes() and 31999 not in turn.audio
            assert len(socket.created) == 1 and pipe.dialog.state == State.IDLE
            assert socket.closed.wait(1)


def test_hybrid_unmatched_command_can_call_tool_once(socket):
    model = Model()
    model.transcribe = Mock(return_value=Transcript("我想歇一陣過五分鐘嗌醒我啦", language="yue"))
    socket.events.extend([*transcript("過五分鐘嗌我"), call(duration=300), call(duration=300)])
    with service(make_app(model, TOKEN)) as cfg:
        cfg.asr.remote.live_on_miss = True
        with pipeline(cfg) as pipe:
            turn = utterance(pipe)
            finish(pipe)
            assert turn.info["live_fallback"] == "rule_miss" and turn.info["intent"] == "timer.set"
            approve_live_timer(pipe, socket)
            assert [t.seconds for t in pipe.responder.ctx.timers.pending()] == [300]
            assert pipe.tts.texts == ["要幫你計五分鐘，確認開始嗎？", "好，五分鐘後叫你。"]


def test_hybrid_reuses_cached_coaching_without_calling_edge_again(socket, tmp_path):
    from catman_io.tts.edge import EdgeTTS

    model = Model()
    model.transcribe = Mock(return_value=Transcript("现在几点", language="zh"))
    socket.events.extend([*transcript("现在几点"), call("time_now", spoken_language="zh")])
    tts = EdgeTTS(cache_dir=tmp_path / "tts")

    async def synthesize(text, on_audio):
        return np.full(1600, 800, dtype=np.int16)

    with service(make_app(model, TOKEN)) as cfg:
        cfg.asr.remote.live_on_miss = True
        tts._fetch = synthesize
        _prewarm(tts, cfg, threading.Event())
        tts._fetch = Mock(side_effect=OSError("offline"))
        with pipeline(cfg) as pipe:
            pipe.tts = tts
            turn = utterance(pipe)
            finish(pipe)
            tts._fetch.assert_not_called()
            assert turn.status == "ok" and turn.info["intent"] == "teach"
            assert "而家幾點" in turn.info["reply_text"] and not turn.info.get("action_ok")
            assert len(pipe.speaker.output.audio) == 3200


def test_hybrid_tutor_never_executes_a_matching_command(socket):
    model = Model()
    model.transcribe = Mock(return_value=Transcript("計時五分鐘", language="yue"))
    socket.events.extend([*transcript("計時五分鐘"), speech("講得好好呀。", "practice", "yue")])
    with service(make_app(model, TOKEN)) as cfg:
        cfg.asr.remote.live_on_miss = True
        cfg.live.mode = "tutor"
        with pipeline(cfg) as pipe:
            turn = utterance(pipe)
            finish(pipe)
            assert turn.info["live_fallback"] == "tutor" and not pipe.responder.ctx.timers.pending()
            assert [tool["name"] for tool in socket.created[0][1]] == ["speak"]


def test_hybrid_barge_in_streams_new_voice_without_replaying_first_audio(socket):
    model = Model()
    model.transcribe = Mock(return_value=Transcript("講個故事", language="yue"))
    socket.events.extend([*transcript("講個故事"), *transcript("從前有隻貓。", "model")])
    with service(make_app(model, TOKEN)) as cfg:
        cfg.asr.remote.live_on_miss = True
        with pipeline(cfg) as pipe:
            first = utterance(pipe)
            until(lambda: first.info.get("live_audio_started"))
            frames(pipe, 0)
            assert pipe.dialog.state == State.SPEAKING
            n = len(socket.inputs)
            frames(pipe, 22, 5)
            until(lambda: len(socket.inputs) > n)
            second = pipe.dialog.turn
            assert second.barge_in and first.cancelled.is_set() and first.status == "cancelled"
            assert second.info["live_fallback"] == "barge_in" and pipe.remote.current is None
            socket.events.extend([*transcript("好啦"), speech("好呀。", "chat", "yue")])
            frames(pipe, 0, 8)
            finish(pipe)
            assert model.transcribe.call_count == len(socket.created) == 1
            assert second.status == "ok" and second.info["reply_text"] == "好呀。"
            assert b"".join(socket.inputs) == first.audio.tobytes() + second.audio.tobytes()
            assert 11 not in second.audio


def test_wake_while_streaming_followup_discards_the_interrupted_input(socket):
    model = Model()
    model.transcribe = Mock(
        side_effect=[Transcript("想同你傾偈", language="yue"), Transcript("而家幾點", language="yue")]
    )
    socket.events.extend([*transcript("想同你傾偈"), speech("好呀，想傾咩呀？", "clarify", "yue")])
    with service(make_app(model, TOKEN)) as cfg:
        cfg.asr.remote.live_on_miss = True
        with pipeline(cfg) as pipe:
            utterance(pipe)
            finish(pipe)
            n = len(socket.inputs)
            frames(pipe, 22, 5)
            until(lambda: len(socket.inputs) > n)
            interrupted = pipe.dialog.turn
            wake(pipe)
            until(lambda: pipe.turns_done == 2)
            assert socket.closed.wait(1) and interrupted.cancelled.is_set()
            assert not pipe.dialog.live and pipe.dialog.turn is not interrupted
            new = utterance(pipe, 33)
            finish(pipe)
            assert new.info["tier"] == "rule" and new.info["intent"] == "time.now"
            assert model.transcribe.call_count == 2 and 22 not in new.audio
            assert 33 not in np.frombuffer(b"".join(socket.inputs), dtype="<i2")
            assert sum(e["event_type"] == "input.audio.activity_end" for e in socket.sent) == 1


def test_hybrid_returns_to_asr_at_followup_timeout(socket):
    now = [0.0]
    model = Model()
    model.transcribe = Mock(return_value=Transcript("有冇故事", language="yue"))
    socket.events.extend([*transcript("有冇故事"), speech("想聽邊類呀？", "clarify", "yue")])
    with service(make_app(model, TOKEN)) as cfg:
        cfg.asr.remote.live_on_miss = True
        with pipeline(cfg) as pipe:
            pipe.clock = lambda: now[0]
            utterance(pipe)
            finish(pipe)
            assert pipe.dialog.state == State.FOLLOWUP and socket.connected
            now[0] += cfg.dialog.followup_question_seconds + 0.1
            frames(pipe, 0)
            assert pipe.dialog.state == State.IDLE and socket.closed.wait(1)
            assert not pipe.dialog.live
            frames(pipe, 33, 8)
            assert model.transcribe.call_count == len(socket.created) == 1
            assert 33 not in np.frombuffer(b"".join(socket.inputs), dtype="<i2")


@pytest.mark.parametrize("scenario", ["empty", "auth", "no_fallback", "failed_action"])
def test_hybrid_does_not_handoff_empty_auth_disabled_outage_or_failed_action(scenario, socket):
    model = Model()
    text = "" if scenario == "empty" else "計時五分鐘"
    model.transcribe = Mock(return_value=Transcript(text, language="yue"))
    app = {"auth": outage(401), "no_fallback": outage(503)}.get(scenario, make_app(model, TOKEN))
    with service(app) as cfg:
        cfg.asr.remote.live_on_miss = True
        with pipeline(cfg, enabled=scenario != "no_fallback") as pipe:
            failed = ActionResult(say="做唔到。", ok=False, error="test failure")
            pipe.responder.registry.run = Mock(return_value=failed)
            turn = utterance(pipe)
            if scenario == "failed_action":
                finish(pipe)
                pipe.responder.registry.run.assert_not_called()
                model.transcribe.return_value = Transcript("確認")
                turn = utterance(pipe, 22)
                finish(pipe)
                assert not turn.info["action_ok"] and pipe.tts.texts[-1] == "做唔到。"
                pipe.responder.registry.run.assert_called_once()
            else:
                expected = TranscriptEmpty if scenario == "empty" else TurnFailed
                assert isinstance(pipe.events.get(timeout=3), expected)
                pipe.responder.registry.run.assert_not_called()
            socket.factory.assert_not_called()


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
        approve_live_timer(pipe, socket)
        assert [t.seconds for t in pipe.responder.ctx.timers.pending()] == [300]
        assert pipe.tts.texts == ["要幫你計五分鐘，確認開始嗎？", "好，五分鐘後叫你。"]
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
                approve_live_timer(pipe, socket)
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
        assert model.transcribe.call_count == 1 and len(socket.created) == 1
        assert b"".join(socket.inputs) == first.audio.tobytes() + second.audio.tobytes()
        approve_live_timer(pipe, socket)
        assert [t.seconds for t in pipe.responder.ctx.timers.pending()] == [180]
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
            assert not pipe.responder.ctx.timers.pending()
            if scenario == "healthy":
                model.transcribe.return_value = Transcript("確認")
                utterance(pipe, 22)
                finish(pipe)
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
    socket.events.extend([*transcript("今日幾號，同埋報時。"), call("date_today", more=True), OSError()])
    with service(outage()) as cfg, pipeline(cfg) as pipe:
        turn = utterance(pipe)
        finish(pipe)
        assert turn.status == "error" and len(socket.created) == 1
        assert not pipe.responder.ctx.timers.pending()
        assert turn.info["reply_text"].count("今日係") == 1 and "未確認" in turn.info["reply_text"]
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
                approve_live_timer(pipe, socket)
                assert [t.seconds for t in pipe.responder.ctx.timers.pending()] == [300]
            expected = [("/explicit", turn.audio.tobytes())] if cause.startswith("fixed") else []
            assert gw.posts == expected
