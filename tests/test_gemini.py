"""Gemini Live 的传输和密钥测试。服务端只监听测试机回环地址，不使用真实 API。"""

import argparse
import asyncio
import base64
import json

import pytest

from catman_io.cli import _voice_config, main
from catman_io.config import Config, ConfigError, LiveConfig, websocket_proxy
from catman_io.stream import gemini
from catman_io.stream.bidi import Bidi
from catman_io.stream.gemini import GeminiSocket, LiveBusy, LiveError, read_key


def test_key_file_and_precedence(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY_FILE", raising=False)
    cfg = LiveConfig()
    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        read_key(cfg)
    path = tmp_path / "gemini-aistudio-apikey.txt"
    path.write_text("\ufefffake-default-key\r\n", "utf-8")
    assert read_key(cfg) == "fake-default-key"
    other = tmp_path / "other"
    other.write_text("other-key\n", "utf-8")
    monkeypatch.setenv("GEMINI_API_KEY_FILE", str(other))
    assert read_key(cfg) == "other-key"
    monkeypatch.setenv("GEMINI_API_KEY", "env-key")
    assert read_key(cfg) == "env-key"
    with pytest.raises(ConfigError):
        read_key(LiveConfig(api_key_env="NO_SUCH_KEY"))
    for invalid in ["x\nsecond-line", "含空格 dummy", "GEMINI_API_KEY=dummy", "x\r\nHeader: x"]:
        monkeypatch.setenv("GEMINI_API_KEY", invalid)
        with pytest.raises(ConfigError) as raised:
            read_key(cfg)
        assert invalid not in str(raised.value)
    assert "key" not in capsys.readouterr().out


def test_opt_in_and_no_asr_take_precedence(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY_FILE", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    args = argparse.Namespace(config=None, live=False, no_asr=False, no_tts=False)
    assert not _voice_config(args).live.enabled
    args.live = True
    with pytest.raises(ConfigError):
        _voice_config(args)
    monkeypatch.setenv("GEMINI_API_KEY", "never-print-this")
    assert _voice_config(args).live.enabled
    assert "never-print-this" not in capsys.readouterr().out
    path = tmp_path / "live.yaml"
    path.write_text("live: {enabled: true, mode: tutor, idle_seconds: 0}", "utf-8")
    args.config, args.live, args.no_asr, args.no_tts = path, False, True, True
    monkeypatch.delenv("GEMINI_API_KEY")
    cfg = _voice_config(args)
    assert not cfg.live.enabled and cfg.asr.backend == cfg.tts.backend == "none"
    for invalid in (
        "mode: typos",
        "idle_seconds: -1",
        "max_tool_calls: 0",
        "max_turns: -1",
        "memory: {enabled: xxx}",
        "memory: {keep_days: 0}",
        "memory: {max_bytes: 1024}",
        "memory: {max_bytes: 67108864}",
        "memory: {recent_turns: -1}",
        "memory: {recent_turns: 17}",
        "memory: {recent_hours: 0}",
        "memory: {recent_chars: 0}",
        "memory: {short_hours: 0}",
        "memory: {short_chars: 16385}",
        "memory: {long_chars: -1}",
        "history_turns: -1",
        "history_turns: 257",
        "history_chars: 100",
        "history_chars: 65537",
        "api_key: in-yaml",
        "model: gemini-live-duplex-1",
        "web_max_clients: -1",
    ):
        path.write_text("live: {" + invalid + "}", "utf-8")
        with pytest.raises(ConfigError):
            Config.load(path)


@pytest.mark.parametrize("flag", ["--live-only", "--live"])
def test_webdemo_live_only_overrides_remote_for_one_run(flag, monkeypatch):
    configs = []
    monkeypatch.setattr("catman_io.webdemo.server.run", lambda **kwargs: configs.append(kwargs["cfg"]))
    monkeypatch.setenv("GEMINI_API_KEY", "local-test-live")
    args = ["webdemo", "-c", "config.remote.yaml"]
    assert main([*args, flag]) == 0
    assert configs[-1].live.enabled and not configs[-1].live_fallback_enabled
    assert main(args) == 0
    assert not configs[-1].live.enabled and configs[-1].live_fallback_enabled


def test_hybrid_is_explicit_and_respects_voice_mode_overrides(monkeypatch, capsys):
    assert not Config.load("config.remote.yaml").hybrid_enabled
    assert not Config().asr.remote.live_on_miss
    monkeypatch.setenv("GEMINI_API_KEY", "local-test-live")
    args = argparse.Namespace(config="config.hybrid.yaml", live=False, no_asr=False, no_tts=False)
    monkeypatch.setattr(gemini, "read_key", lambda _: pytest.fail("early key lookup"))
    cfg = _voice_config(args)
    assert cfg.hybrid_enabled and cfg.live_fallback_enabled and cfg.uses_live and not cfg.live.enabled
    assert "rule misses" in capsys.readouterr().out
    args.no_asr = True
    assert not _voice_config(args).uses_live
    args.no_asr, args.live = False, True
    monkeypatch.setattr(gemini, "read_key", read_key)
    live = _voice_config(args)
    assert live.live.enabled and not live.hybrid_enabled and not live.live_fallback_enabled


@pytest.mark.parametrize("command", ["run", "webdemo"])
def test_live_only_and_no_asr_are_mutually_exclusive(command):
    with pytest.raises(SystemExit) as exc:
        main([command, "--live-only", "--no-asr"])
    assert exc.value.code == 2


def test_proxy_for_both_services(monkeypatch):
    import catman_io.config as config

    proxies = {"https": "http://127.0.0.1:8001", "http": "http://example.invalid"}
    monkeypatch.setattr(config, "getproxies", lambda: proxies)
    monkeypatch.setattr(config, "proxy_bypass", lambda host: host == "localhost")
    assert websocket_proxy(gemini.HOST) == proxies["https"]
    assert websocket_proxy("speech.platform.bing.com") == proxies["https"]
    proxies["wss"] = "http://127.0.0.1:9090"
    assert websocket_proxy(gemini.HOST) == proxies["wss"]
    assert websocket_proxy("localhost") is None


@pytest.mark.parametrize(
    ("hint", "seconds"),
    [("Please retry in 15h30m52s or upgrade", 55852), ("retry in 1m 1.4s", 62), ("12", 12), ("", 60)],
)
def test_retry_hint_only(hint, seconds):
    busy = LiveBusy(hint)
    assert busy.retry_after == seconds
    assert "upgrade" not in str(busy)


def test_usage_precedes_turn_end_and_only_contains_counters():
    bidi = Bidi()
    bidi.decode(
        {
            "usageMetadata": {
                "promptTokenCount": 18004,
                "responseTokenCount": 273,
                "cachedContentTokenCount": 4096,
                "totalTokenCount": "not-a-number",
                "extra": "secret",
                "promptTokensDetails": [
                    {"modality": "TEXT", "tokenCount": 4263},
                    {"modality": "AUDIO", "tokenCount": 502},
                    {"modality": "secret", "tokenCount": 42},
                ],
            },
            "serverContent": {"turnComplete": True},
        }
    )
    assert bidi.events.popleft() == {
        "event_type": "usage",
        "counts": {
            "promptTokenCount": 18004,
            "responseTokenCount": 273,
            "cachedContentTokenCount": 4096,
            "TEXT": 4263,
            "AUDIO": 502,
        },
    }
    assert bidi.events.popleft()["status"] == "idle"


def test_local_websocket_wire(monkeypatch):
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    received = []
    headers = {}
    key = "testing-wire-only"
    monkeypatch.setenv("GEMINI_API_KEY", key)
    monkeypatch.setattr(gemini, "websocket_proxy", lambda _: None)

    async def handler(request):
        headers.update(url=str(request.rel_url), key=request.headers.get("x-goog-api-key"))
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        received.append(await ws.receive_json())
        await ws.send_bytes(b'{"event_type":"interaction.created","interaction_id":"x"}')
        for _ in range(3):
            received.append(await ws.receive_json())
        await ws.send_json({"event_type": "output.audio.append", "data": "ignored"})
        await ws.send_bytes(json.dumps({"event_type": "output.transcript.start", "source": "user"}).encode())
        await ws.send_json({"event_type": "output.transcript.delta", "text": "你好"})
        received.append(await ws.receive_json())
        await ws.send_json({"event_type": "interaction.completed"})
        await ws.close()
        return ws

    async def run():
        app = web.Application()
        app.router.add_get("/live", handler)
        async with TestServer(app) as server:
            monkeypatch.setattr(gemini, "ENDPOINT", str(server.make_url("/live").with_scheme("ws")))
            socket = GeminiSocket(LiveConfig(model="gemini-live-1"))
            try:
                await socket.connect("粵語", [{"type": "function", "name": "test"}], history="之前")
                assert socket.connected
                await socket.send("input.audio.activity_start")
                await socket.audio(b"\x01\x00\x00\x80")
                await socket.send("input.audio.activity_end")
                assert (await socket.receive())["source"] == "user"
                assert (await socket.receive())["text"] == "你好"
            finally:
                await socket.close()
            assert not socket.connected

    asyncio.run(asyncio.wait_for(run(), 5))
    assert headers == {"url": "/live", "key": key}
    assert key not in str(received)
    assert [e["event_type"] for e in received] == [
        "interaction.create",
        "input.audio.activity_start",
        "input.audio.append",
        "input.audio.activity_end",
        "interaction.complete",
    ]
    setup = received[0]
    assert setup["model"] == "gemini-live-1" and setup["store"] is False
    assert setup["input_mode"] == "silent" and setup["input"] == "之前"
    assert setup["generation_config"]["audio_config"]["vad_mode"] == "manual"
    assert base64.b64decode(received[2]["data"]) == b"\x01\x00\x00\x80"


def test_websocket_errors_and_redirect(monkeypatch):
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    key = "dummy-that-must-never-appear"
    monkeypatch.setenv("GEMINI_API_KEY", key)
    monkeypatch.setattr(gemini, "websocket_proxy", lambda _: None)
    redirected = []

    async def handler(request):
        path = request.path
        if path == "/redirect":
            raise web.HTTPFound("/unsafe")
        if path == "/unsafe":
            redirected.append(True)
        if path == "/429":
            raise web.HTTPTooManyRequests(headers={"Retry-After": "23"})
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.receive_json()
        codes = {"/busy": "rate_limit_exceeded", "/quota": "quota_exceeded", "/requests": "too_many_requests"}
        code = codes.get(path, key)
        status = "RESOURCE_EXHAUSTED" if path == "/exhausted" else ""
        await ws.send_json(
            {
                "event_type": "error",
                "error": {"code": code, "status": status, "message": f"{key} Please retry in 12h1s"},
            }
        )
        await ws.close()
        return ws

    async def run():
        app = web.Application()
        app.router.add_get("/{path}", handler)
        async with TestServer(app) as server:
            for path, delay in [
                ("429", 23),
                ("busy", 43201),
                ("quota", 43201),
                ("requests", 43201),
                ("exhausted", 43201),
                ("error", 0),
                ("redirect", 0),
            ]:
                monkeypatch.setattr(gemini, "ENDPOINT", str(server.make_url("/" + path).with_scheme("ws")))
                socket = GeminiSocket(LiveConfig(model="gemini-live-1"))
                try:
                    with pytest.raises(LiveError) as raised:
                        await socket.connect("", [])
                    assert key not in str(raised.value)
                    if delay:
                        assert isinstance(raised.value, LiveBusy) and raised.value.retry_after == delay
                finally:
                    await socket.close(abort=True)

    asyncio.run(asyncio.wait_for(run(), 5))
    assert not redirected


def test_gemini_four_default_websocket_and_silent_history(monkeypatch):
    from aiohttp import WSMsgType, web
    from aiohttp.test_utils import TestServer

    from catman_io.stream.tools import SPEAK

    key = "fake-header-only"
    monkeypatch.setenv("GEMINI_API_KEY", key)
    monkeypatch.setattr(gemini, "websocket_proxy", lambda _: None)
    messages = []
    headers = {}

    async def server(request):
        headers.update(url=str(request.rel_url), key=request.headers.get("x-goog-api-key"))
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        messages.append(await ws.receive_json())
        await ws.send_bytes(b'{"setupComplete":{}}')
        for _ in range(4):
            messages.append(await ws.receive_json())
        await ws.send_json({"sessionResumptionUpdate": {"newHandle": "not-for-display"}})
        await ws.send_json({"voiceActivity": {"type": "ACTIVITY_START"}})
        await ws.send_json({"serverContent": {"inputTranscription": {"text": "你好"}}})
        await ws.send_json({"serverContent": {"inputTranscription": {"text": "呀！"}}})
        await ws.send_json({"voiceActivity": {"type": "ACTIVITY_END"}})
        call = {"id": "one", "name": "speak", "args": {"text": "你好呀！"}}
        await ws.send_json({"toolCall": {"functionCalls": [call]}})
        messages.append(await ws.receive_json())
        parts = [{"inlineData": {"data": "ignore"}}, {"thought": True, "text": "hidden"}]
        await ws.send_json({"serverContent": {"modelTurn": {"parts": parts}}})
        await ws.send_json({"serverContent": {"outputTranscription": {}}})
        await ws.send_json({"serverContent": {"outputTranscription": {"text": "輸出"}}})
        await ws.send_json({"serverContent": {"generationComplete": True}})
        await ws.send_json({"serverContent": {"turnComplete": True}})
        await ws.send_json({"goAway": {"timeLeft": "5s"}})
        assert (await ws.receive()).type == WSMsgType.CLOSE
        return ws

    async def run():
        app = web.Application()
        app.router.add_get("/bidi", server)
        async with TestServer(app) as service:
            monkeypatch.setattr(gemini, "BIDI_ENDPOINT", str(service.make_url("/bidi").with_scheme("ws")))
            socket = GeminiSocket(LiveConfig())
            try:
                await socket.connect("粵語", [SPEAK], history="之前")
                await socket.send("input.audio.activity_start")
                await socket.audio(b"\x01\x00\x00\x80")
                await socket.send("input.audio.activity_end")
                assert (await socket.receive())["source"] == "user"
                assert (await socket.receive())["text"] == "你好"
                assert (await socket.receive())["text"] == "呀！"
                tool = await socket.receive()
                assert tool["call_id"] == "one" and tool["arguments"]["text"] == "你好呀！"
                await socket.send("function_result", name="speak", call_id="one", result={"ok": True})
                assert (await socket.receive())["source"] == "model"
                assert (await socket.receive())["text"] == "輸出"
                assert (await socket.receive())["event_type"] == "output.transcript.stop"
                assert (await socket.receive())["event_type"] == "output.transcript.stop"
                assert (await socket.receive())["status"] == "idle"
                assert (await socket.receive())["event_type"] == "interaction.requires_reconnection"
            finally:
                await socket.close()

    asyncio.run(asyncio.wait_for(run(), 5))
    assert headers == {"url": "/bidi", "key": key}
    assert key not in str(messages)
    setup = messages[0]["setup"]
    assert setup["model"] == "models/gemini-4-live"
    assert setup["generationConfig"] == {"responseModalities": ["AUDIO"]}
    assert setup["inputAudioTranscription"] == setup["outputAudioTranscription"] == {}
    assert setup["contextWindowCompression"] == {"slidingWindow": {}}
    assert setup["realtimeInputConfig"]["automaticActivityDetection"]["disabled"]
    assert setup["tools"][0]["functionDeclarations"][0]["parametersJsonSchema"] == SPEAK["parameters"]
    assert setup["historyConfig"]["initialHistoryInClientContent"]
    assert messages[1] == {
        "clientContent": {"turns": [{"role": "user", "parts": [{"text": "之前"}]}], "turnComplete": True}
    }
    assert messages[2] == {"realtimeInput": {"activityStart": {}}}
    audio = messages[3]["realtimeInput"]["audio"]
    assert audio["mimeType"] == "audio/pcm;rate=16000"
    assert base64.b64decode(audio["data"]) == b"\x01\x00\x00\x80"
    assert messages[4] == {"realtimeInput": {"activityEnd": {}}}
    assert messages[5]["toolResponse"]["functionResponses"] == [
        {"id": "one", "name": "speak", "response": {"ok": True}, "scheduling": "SILENT"}
    ]


def test_bidi_parallel_tools_one_response_and_no_leaks_across_turns():
    bidi = Bidi()
    calls = [{"name": name, "id": name, "args": {}} for name in ("time_now", "date_today")]
    packet = {"toolCall": {"functionCalls": calls}}

    def respond(name, *, spoken=False):
        return bidi.encode(
            "function_result",
            {"call_id": name, "name": name, "result": {"ok": True, "spoken": spoken}},
        )

    bidi.decode(packet)
    assert bidi.events.popleft()["arguments"]["more"] is True
    assert respond("time_now") is None
    assert bidi.events.popleft()["name"] == "date_today"
    batch = respond("date_today")["toolResponse"]["functionResponses"]
    assert [r["id"] for r in batch] == ["time_now", "date_today"]
    assert respond("date_today") is None
    bidi.decode(packet)
    bidi.events.popleft()
    blocked = respond("time_now", spoken=True)["toolResponse"]["functionResponses"]
    assert blocked[-1]["response"] == {"ok": False, "skipped": True}
    assert not bidi.events

    # 上一轮迟到的请求在会话层被忽略。新一轮首条响应不能因此被卡住。
    bidi.decode(packet)
    bidi.events.clear()
    bidi.decode({"voiceActivity": {"type": "ACTIVITY_START"}})
    bidi.decode({"toolCall": {"functionCalls": [calls[0]]}})
    assert not bidi.events and bidi.deadline is not None
    bidi.decode({"voiceActivity": {"type": "ACTIVITY_END"}})
    assert not bidi.events and bidi.deadline is not None
    bidi.decode({"serverContent": {"inputTranscription": {"text": "幾點呀"}}})
    assert bidi.deadline is None and bidi.events.popleft()["source"] == "user"
    assert bidi.events.popleft()["text"] == "幾點呀"
    assert bidi.events.popleft()["name"] == "time_now"
    assert len(respond("time_now")["toolResponse"]["functionResponses"]) == 1
    bidi.decode(packet)
    bidi.events.clear()
    bidi.decode({"toolCallCancellation": {"ids": ["time_now", "date_today"]}})
    assert bidi.events.popleft()["event_type"] == "output.interrupted"
    assert respond("time_now") is None


def test_bidi_waits_for_utterance_end_even_if_text_starts_before_tool():
    bidi = Bidi()
    bidi.decode({"voiceActivity": {"type": "ACTIVITY_START"}})
    bidi.decode({"serverContent": {"inputTranscription": {"text": "幫我計五分鐘"}}})
    bidi.decode({"toolCall": {"functionCalls": [{"id": "t", "name": "timer_set"}]}})
    assert bidi.deadline is not None
    assert not any(e["event_type"] == "function_call" for e in bidi.events)
    bidi.decode({"serverContent": {"inputTranscription": {"text": "呢句講得啱唔啱", "finished": True}}})
    assert bidi.deadline is None
    assert bidi.events[-1]["name"] == "timer_set" and not bidi.events[-1].get("input_incomplete")
    assert bidi.events[-2]["event_type"] == "output.transcript.stop"


@pytest.mark.parametrize(
    "code,reason,signal,part",
    [
        (1007, "quota exceeded. retry in 12s", "quota", "12s"),
        (1011, "Quota exceeded for InputTokensPerMinute.", "tpm", "60s"),
        (1011, "RESOURCE_EXHAUSTED", "resource_exhausted", "60s"),
        (1013, "", "try_again_later", "60s"),
        (1007, "input token count exceeds limit", None, "context limit"),
        (1007, "too many function declarations", None, "declaration limit"),
        (1007, "", None, "1007"),
    ],
)
def test_bidi_websocket_close_reason_is_private(monkeypatch, code, reason, signal, part):
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    monkeypatch.setenv("GEMINI_API_KEY", "private-key")
    monkeypatch.setattr(gemini, "websocket_proxy", lambda _: None)

    async def handler(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.receive_json()
        await ws.close(code=code, message=f"private-key {reason}".encode())
        return ws

    async def run():
        app = web.Application()
        app.router.add_get("/bidi", handler)
        async with TestServer(app) as server:
            monkeypatch.setattr(gemini, "BIDI_ENDPOINT", str(server.make_url("/bidi").with_scheme("ws")))
            socket = GeminiSocket(LiveConfig())
            try:
                with pytest.raises(LiveError) as exc:
                    await socket.connect("system", [])
                assert "private-key" not in str(exc.value)
                assert part in str(exc.value)
                assert getattr(exc.value, "signal", None) == signal
            finally:
                await socket.close()

    asyncio.run(asyncio.wait_for(run(), 5))
