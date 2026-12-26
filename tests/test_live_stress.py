"""单路 Live 压测只用假连接验证，不能读取密钥或执行真实动作。"""

import argparse
import asyncio
import json
from collections import deque

import numpy as np
import pytest

from catman_io.config import LiveConfig
from catman_io.stream.bidi import Bidi
from catman_io.stream.gemini import LiveBusy, LiveError
from scripts import live_stress


class Socket:
    config = LiveConfig()

    def __init__(self, *events):
        self.events = deque(events)
        self.connects = 0
        self.sent = []
        self.audio_in = []
        self.aborted = None

    async def connect(self, prompt, tools, *, history):
        self.connects += 1
        self.history = history
        assert "小貓人" in prompt
        names = {t["name"] for t in tools}
        assert len(names) == len(tools) == 64 and "time_now" in names and "delegate" not in names

    async def send(self, kind, **fields):
        self.sent.append((kind, fields))

    async def audio(self, pcm):
        self.audio_in.append(pcm)

    async def receive(self):
        item = self.events.popleft()
        if isinstance(item, Exception):
            raise item
        return item

    async def close(self, *, abort):
        self.aborted = abort


def run(socket, capsys, history_turns=0, realtime_examples=0, turns=2):
    args = argparse.Namespace(
        tools=64,
        turns=turns,
        speed=4,
        result_rows=8,
        history_turns=history_turns,
        realtime_examples=realtime_examples,
    )
    clips = [np.array([123, -456], np.int16)]
    status = asyncio.run(live_stress.run(socket, args, clips))
    assert socket.connects == 1
    out = capsys.readouterr().out
    assert "private" not in out
    assert "第1次練習" not in out
    return status, [json.loads(line) for line in out.splitlines()]


def test_multiple_turns_one_connection_bounded_synthetic_results(capsys):
    def call(cid, more):
        return {
            "event_type": "function_call",
            "call_id": cid,
            "name": "time_now",
            "arguments": {"more": more, "secret": "private"},
        }

    idle = {"event_type": "interaction.status_update", "status": "idle"}
    socket = Socket(
        call("a", True),
        call("b", False),
        {"event_type": "usage", "counts": {"promptTokenCount": 118000}},
        idle,
        call("c", False),
        idle,
    )
    status, rows = run(socket, capsys)
    assert status == 0 and socket.aborted is False and len(socket.audio_in) == 2
    assert not socket.history
    assert not any(event == "input.text" for event, _ in socket.sent)
    replies = [fields["result"] for name, fields in socket.sent if name == "function_result"]
    assert all(r["simulated"] for r in replies)
    assert [len(r.get("samples", [])) for r in replies] == [8, 0, 8]
    assert rows[2]["usage"] == {"promptTokenCount": 118000} and rows[3]["usage"] == {}
    assert rows[2]["sample_bytes"] == len(json.dumps(replies[0]["samples"], separators=(",", ":")))
    assert rows[2]["calls"] == 2 and rows[3]["calls"] == 1
    assert rows[-1]["signal"] == "complete" and rows[-1]["peak_turns_60s"] == 2


@pytest.mark.parametrize("turns", [32, 256])
def test_simulated_history_only_in_setup(capsys, turns):
    idle = {"event_type": "interaction.status_update", "status": "idle"}
    socket = Socket(idle, idle)
    status, rows = run(socket, capsys, turns)
    assert status == 0
    assert len(socket.history) == rows[0]["history_chars"] <= 65536
    assert len(json.loads(socket.history.split("\n", 1)[1])) == rows[0]["history_turns"] == turns
    assert "第1次練習" not in str(socket.sent)


def test_realtime_text_quota_reproduction_stops_at_fourth_turn(capsys):
    idle = {"event_type": "interaction.status_update", "status": "idle"}
    socket = Socket(idle, idle, idle, LiveBusy("private"))
    status, rows = run(socket, capsys, realtime_examples=112, turns=4)
    assert status == 2 and not socket.history and socket.aborted
    assert rows[-1]["completed"] == 3 and rows[-1]["signal"] == "quota"
    assert rows[-2]["turn"] == 4 and rows[-2]["retry_seconds"] == 60
    counts = [r["chars"] for r in rows if r["event"] == "extra_text"]
    assert counts == [24240, 24348, 24348, 24348]
    payloads = [Bidi().encode(kind, fields) for kind, fields in socket.sent if kind == "input.text"]
    assert [len(d["realtimeInput"]["text"]) for d in payloads] == counts
    assert "第448次練習" in payloads[-1]["realtimeInput"]["text"]


def test_handshake_quota_stops_before_sending_audio(capsys):
    class BusySocket(Socket):
        async def connect(self, prompt, tools, *, history):
            self.connects += 1
            raise LiveBusy("private", signal="http_429")

    socket = BusySocket()
    status, rows = run(socket, capsys)
    assert status == 2 and not socket.audio_in and not socket.sent
    assert rows[-2]["stage"] == "connect" and rows[-1]["signal"] == "http_429"


@pytest.mark.parametrize(
    ("error", "exit_code", "signal"),
    [
        (LiveBusy("private TokensPerMinute retry in 14s"), 2, "tpm"),
        (LiveBusy("private", signal="resource_exhausted"), 2, "resource_exhausted"),
        (LiveBusy("private", signal="try_again_later"), 2, "try_again_later"),
        (LiveError("unexpected end"), 1, "error"),
        (RuntimeError("private"), 1, "error"),
    ],
)
def test_no_retry_even_if_quota_signal_is_ambiguous(capsys, error, exit_code, signal):
    socket = Socket(error)
    status, rows = run(socket, capsys)
    assert status == exit_code and socket.aborted is True and len(socket.audio_in) == 1
    assert rows[-1]["completed"] == 0 and rows[-1]["signal"] == signal
    assert rows[-2]["stage"] == "turn"
    if signal == "tpm":
        assert rows[-2]["retry_seconds"] == 14


@pytest.mark.parametrize(
    "arg",
    [
        "--turns=0",
        "--tools=9999",
        "--result-rows=-1",
        "--speed=40",
        "--history-turns=257",
        "--realtime-examples=113",
        "--realtime-examples=57",
    ],
)
def test_invalid_load_stops_before_reading_audio(arg):
    with pytest.raises(SystemExit) as exc:
        live_stress.main([arg, "no-file.wav"])
    assert exc.value.code == 2
