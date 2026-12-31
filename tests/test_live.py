"""Live 会话回归。覆盖实测出现的事件顺序，不消耗 API 配额。"""

import asyncio
import datetime
import json
import threading
import time
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from catman_io.config import Config
from catman_io.dialog import Turn
from catman_io.journal import build_record
from catman_io.responder import build_responder
from catman_io.stream.bidi import Bidi
from catman_io.stream.gemini import LiveBusy, LiveError
from catman_io.stream.session import BUSY, PROGRESS, UNAVAILABLE, UNCLEAR, LiveSession, LiveWorker
from catman_io.stream.tools import LiveTools, setup


def event(kind, **fields):
    return {"event_type": kind, **fields}


IDLE = event("interaction.status_update", status="idle")


def transcript(text, source="user"):
    return [
        event("output.transcript.start", source=source, transcript_id=source),
        event("output.transcript.delta", text=text, transcription_type="final", transcript_id=source),
        event("output.transcript.stop", transcript_id=source),
    ]


def call(name="timer_set", cid="1", **args):
    return event(
        "function_call",
        name=name,
        call_id=cid,
        arguments={"spoken_language": "yue", "request_kind": "command", **args},
    )


def speech(text, kind="teach", lang="zh"):
    return event(
        "function_call",
        name="speak",
        call_id="s",
        arguments={"text": text, "kind": kind, "spoken_language": lang},
    )


class FakeSocket:
    def __init__(self):
        self.connected = False
        self.inputs = []
        self.created = []
        self.sent = []
        self.events = deque()
        self.closed = threading.Event()
        self.failure = None

    async def connect(self, instruction, tools, *, history=""):
        self.created.append((instruction, tools, history))
        if self.failure:
            raise self.failure
        self.connected = True

    async def send(self, kind, **fields):
        assert self.connected
        self.sent.append(event(kind, **fields))

    async def audio(self, raw):
        assert self.connected
        self.inputs.append(raw)

    async def receive(self):
        if not self.events:
            await asyncio.Event().wait()
        item = self.events.popleft()
        if isinstance(item, Exception):
            raise item
        if callable(item):
            return await item()
        return item

    async def close(self, *, abort=False):
        self.closed.set()
        self.connected = False


@pytest.fixture
def session(tmp_path):
    cfg = Config(data_dir=str(tmp_path))
    cfg.live.enabled = True
    cfg.live.response_timeout = 1
    cfg.intent.llm.enabled = cfg.brain.llm.enabled = True  # 两个旧客户端都不能启动或读自己的 key
    r = build_responder(cfg)
    assert not r.brain and not r.router.llm
    r.ctx.now = lambda: datetime.datetime(2026, 2, 9, 12, 30)
    return LiveSession(r, FakeSocket())


def make_turn(i=1, **fields):
    pcm = np.arange(-3000, 3000, dtype=np.int16)
    return Turn(str(i), i, audio=pcm, t_speech_end=0.0, **fields)


async def ask(session, *events, turn=None, speak=None):
    turn = turn or make_turn(session.turns + 1, followup=bool(session.turns))
    session.socket.events.extend(events)
    spoken = []

    async def output(text, progress):
        spoken.append((text, progress))
        if speak:
            await speak(text, progress)
        if not progress:
            turn.info["reply_text"] = turn.info.get("reply_text", "") + text

    await session.start(turn)
    await session.push(turn.audio[:1280])
    await session.push(turn.audio[1280:2560])
    result = await session.respond(turn, output)
    return turn, spoken, result


def timers(session):
    return [t.seconds for t in session.responder.ctx.timers.pending()]


def results(session):
    return [x for x in session.socket.sent if x["event_type"] == "function_result"]


async def approve(session, text="確認", lang="yue"):
    assert session.confirmation and results(session)[-1]["result"]["confirmation_required"]
    turn, spoken, resp = await ask(
        session, *transcript(text), call("confirm_action", accept=True, spoken_language=lang)
    )
    assert turn.info["confirmation"] == "confirmed" and session.confirmation is None
    return turn, spoken, resp


def test_cantonese_timer_requires_confirmation_and_no_echo(session):
    async def run():
        t, audio, res = await ask(
            session,
            *transcript("幫我計 5分鐘。"),
            call(duration=300),
            *transcript("再確認一次。", "model"),
            call("timer_cancel"),
            IDLE,
        )
        assert res.ok and res.followup and audio == [("要幫你計五分鐘，確認開始嗎？", False)]
        assert not timers(session) and "action_ok" not in t.info
        socket = session.socket
        assert b"".join(socket.inputs) == t.audio.tobytes()
        assert list(map(len, socket.inputs)) == [2560, 2560, 6880]
        assert [x["event_type"] for x in socket.sent] == [
            "input.audio.activity_start",
            "input.audio.activity_end",
            "function_result",
        ]
        assert results(session)[0]["result"]["spoken"]
        assert t.info["live_tools"] == [{"name": "timer.set", "confirmation": "pending"}]
        t, audio, res = await approve(session)
        assert res.ok and audio == [("好，五分鐘後叫你。", False)]
        assert timers(session) == [300]
        rec = build_record(t, "ok")
        assert rec["tier"] == "live" and rec["asr_backend"] == "gemini-4-live"
        assert rec["live_tools"] == [{"name": "timer.set", "ok": True}]
        assert rec["confirmation"] == "confirmed" and "lat_live_ms" in rec
        # 上一轮残留的字幕、动作甚至 idle 都不能串进来。
        t, audio, res = await ask(session, *transcript("而家幾點？"), call("time_now"))
        assert res.ok and "再確認" not in str(audio) and "十二點半" in audio[0][0]
        assert timers(session) == [300] and len(socket.created) == 1
        assert t.info["asr_text"] == "而家幾點？" and "live_connect_ms" not in t.info

    asyncio.run(run())


def test_coach_mandarin_then_accept_cantonese_with_changed_duration(session):
    async def run():
        t, audio, result = await ask(
            session,
            *transcript("帮我计时十分钟"),
            call(duration=600, spoken_language="zh"),
            *transcript("已設定。", "model"),
            IDLE,
        )
        assert result.followup and "唔該幫我計十分鐘呀" in audio[0][0] and not timers(session)
        assert t.info["live_blocked"] and results(session)[0]["is_error"]
        t, audio, result = await ask(session, *transcript("唔該，幫我計五分鐘呀"), call(duration=300))
        assert "五分鐘" in audio[0][0] and not timers(session)
        t, audio, result = await approve(session)
        assert result.ok and timers(session) == [300]
        assert audio == [("好，五分鐘後叫你。", False)] and t.info["asr_lang"] == "yue"

    asyncio.run(run())


@pytest.mark.parametrize(
    "text",
    [
        "帮我计五分钟用粤语怎么说",
        "幫我計五分鐘呢句廣東話講得啱唔啱？",
        "請翻譯，幫我計五分鐘",
        "教我講幫我計五分鐘",
        "我想練習，幫我計五分鐘。",
        "教我用粤语说帮我计五分钟",
        "怎样用粤语表达帮我计五分钟？",
        "唔好真係幫我計五分鐘，只係讀一次。",
        "幫我計五分鐘，我讀得岩唔岩？",
    ],
)
def test_explicit_practice_and_one_imitation_never_act(session, text):
    async def run():
        t, audio, result = await ask(session, *transcript(text), call(duration=300), IDLE)
        assert t.info["live_blocked"] and result.followup and not timers(session)
        t, audio, result = await ask(session, *transcript("幫我計五分鐘"), call(duration=300), IDLE)
        assert "冇做" in audio[0][0] and t.info["live_blocked"] and not timers(session)
        await ask(session, *transcript("幫我計五分鐘"), call(duration=300))
        assert not timers(session)
        await approve(session)
        assert timers(session) == [300]

    asyncio.run(run())


@pytest.mark.parametrize("finish", ["exercise", "timeout", "complete"])
def test_timer_waits_for_rest_of_user_transcript(session, finish):
    bidi = Bidi()
    bidi.decode({"voiceActivity": {"type": "ACTIVITY_START"}})
    bidi.decode({"serverContent": {"inputTranscription": {"text": "幫我計五分鐘"}}})
    args = {"duration": 300, "spoken_language": "yue", "request_kind": "command"}
    bidi.decode({"toolCall": {"functionCalls": [{"name": "timer_set", "id": "t", "args": args}]}})
    if finish == "exercise":
        bidi.decode({"serverContent": {"inputTranscription": {"text": "呢句講得啱唔啱呀？"}}})
    if finish == "timeout":
        bidi.release_early_calls()
    else:
        bidi.decode({"voiceActivity": {"type": "ACTIVITY_END"}})
    t, _, _ = asyncio.run(ask(session, *bidi.events))
    if finish == "complete":
        assert not timers(session) and t.info["confirmation"] == "pending"
        asyncio.run(approve(session))
        assert timers(session) == [300]
    else:
        assert t.info["live_blocked"] and not timers(session)


def test_practice_marked_by_model_only_protects_next_imitation(session):
    async def run():
        await ask(
            session, *transcript("Could you translate this?"), speech("幫我計五分鐘。", kind="practice"), IDLE
        )
        t, _, _ = await ask(session, *transcript("幫我計五分鐘"), call(duration=300), IDLE)
        assert t.info["live_blocked"] and not timers(session)
        await ask(session, *transcript("幫我計五分鐘"), call(duration=300))
        assert not timers(session)
        await approve(session)
        assert timers(session) == [300]

    asyncio.run(run())


def test_chat_about_duration_does_not_arm_a_timer(session):
    async def run():
        await ask(session, *transcript("我學緊粵語"), *transcript("你每日練幾耐呀？", "model"), IDLE)
        t, _, _ = await ask(session, *transcript("十分鐘"), call(duration=600))
        assert t.info["live_blocked"] and not timers(session)

    asyncio.run(run())


def test_missing_or_conflicting_duration_asks_again_then_accepts_slot(session):
    async def run():
        t, audio, result = await ask(session, *transcript("幫我計時"), call(duration=600), IDLE)
        assert result.followup and not timers(session)
        assert t.info["ask"] == "duration" and "幾耐" in audio[0][0]
        rec = build_record(t, "ok")
        assert "action_ok" not in rec and rec["live_tools"] == [{"name": "timer.set", "ask": "duration"}]
        _, audio, result = await ask(session, *transcript("三分鐘。"), call(duration=600), IDLE)
        assert result.followup and "幾耐" in audio[0][0] and not timers(session)
        t, _, result = await ask(session, *transcript("三分鐘。"), call(duration=180), IDLE)
        assert not timers(session) and result.followup
        await approve(session)
        assert timers(session) == [180]
        t, _, _ = await ask(session, *transcript("五分鐘呀。"), call(duration=300), IDLE)
        assert t.info["live_blocked"] and timers(session) == [180]
        t, audio, result = await ask(session, *transcript("幫我計五分鐘。"), call(duration=600), IDLE)
        assert result.followup and "幾耐" in audio[0][0] and timers(session) == [180]

    asyncio.run(run())


@pytest.mark.parametrize("answer,seconds", [("三分钟。", 180), ("3 分钟吧！", 180), ("1.5分钟", 90)])
def test_mandarin_can_fill_only_the_pending_cantonese_timer(session, answer, seconds):
    async def run():
        session.config.history_turns = 0
        _, _, result = await ask(session, *transcript("唔該你幫我計時呀"), call())
        assert result.followup and not timers(session)
        event = call(duration=seconds, spoken_language="zh")
        t, _, result = await ask(session, *transcript(answer), event)
        assert result.ok and result.followup and not timers(session)
        assert t.info["asr_lang"] == "zh" and not t.info.get("live_blocked")
        assert t.info["slots"] == {"duration": seconds}
        assert len(session.socket.created) == 1
        await approve(session, "确认。", "zh")
        assert timers(session) == [seconds]
        t, _, _ = await ask(session, *transcript(answer), event)
        assert t.info["live_blocked"] and timers(session) == [seconds]

    asyncio.run(run())


@pytest.mark.parametrize("answer", ["三十", "30%", "百分之三十。"])
def test_mandarin_volume_followup_with_history(session, answer):
    async def run():
        speaker = session.responder.ctx.speaker = SimpleNamespace(volume=0.6)
        session.history.append({"user": "音量調到五成", "assistant": "好呀"})
        t, _, _ = await ask(session, *transcript("幫我調音量"), call("volume_set"))
        assert t.info["ask"] == "percent" and speaker.volume == 0.6
        t, _, _ = await ask(
            session, *transcript(answer), call("volume_set", percent=30, spoken_language="zh")
        )
        assert not t.info.get("live_blocked") and speaker.volume == 0.6
        await approve(session)
        assert speaker.volume == 0.3

    asyncio.run(run())


@pytest.mark.parametrize(
    "text,extra",
    [
        ("帮我计时三分钟", {}),
        ("三分钟后关灯", {}),
        ("不要三分钟", {}),
        ("三分钟怎么说", {}),
        ("三分钟五分钟", {}),
        ("3 0 分钟", {}),
        ("-3分钟", {}),
        ("三分钟", {"more": True}),
        ("三分钟", {"request_kind": "practice"}),
        ("三分钟", {"request_kind": "uncertain"}),
        ("三分钟", {"spoken_language": "unknown"}),
    ],
)
def test_mandarin_slot_is_not_permission_for_a_new_request(session, text, extra):
    async def run():
        await ask(session, *transcript("幫我計時"), call())
        event = call(duration=180, **{"spoken_language": "zh", **extra})
        t, _, _ = await ask(session, *transcript(text), event)
        assert t.info["live_blocked"] and not timers(session)
        # 即使上一句答非所问也已消耗这次机会。
        t, _, _ = await ask(session, *transcript("三分钟"), call(duration=180, spoken_language="zh"))
        assert t.info["live_blocked"] and not timers(session)

    asyncio.run(run())


@pytest.mark.parametrize(
    "reason",
    ["wake", "barge_in", "cancelled", "forced", "incomplete", "skipped", "reconnect", "dropped", "park"],
)
def test_mandarin_slot_needs_an_uninterrupted_followup(session, reason):
    async def run():
        previous, _, _ = await ask(session, *transcript("幫我計時"), call())
        if reason == "cancelled":
            previous.cancelled.set()
        elif reason == "reconnect":
            await session.close(reset=False)
        elif reason == "dropped":
            session.socket.connected = False
        elif reason == "park":
            session.socket.events.append(event("interaction.requires_reconnection"))
            await session.parked()
        turn = make_turn(
            3 if reason == "skipped" else 2,
            followup=reason != "wake",
            barge_in=reason == "barge_in",
            forced_end=reason == "forced",
        )
        tool = call(duration=180, spoken_language="zh")
        tool["input_incomplete"] = reason == "incomplete"
        t, _, _ = await ask(session, *transcript("三分钟"), tool, turn=turn)
        assert t.info["live_blocked"] and not timers(session)

    asyncio.run(run())


def test_mandarin_slot_conflict_asks_again_instead_of_guessing(session):
    async def run():
        await ask(session, *transcript("幫我計時"), call())
        t, _, _ = await ask(session, *transcript("三分钟"), call(duration=600, spoken_language="zh"))
        assert not timers(session) and t.info["ask"] == "duration"
        await ask(session, *transcript("三分钟"), call(duration=180, spoken_language="zh"))
        assert not timers(session)
        await approve(session)
        assert timers(session) == [180]

    asyncio.run(run())


def test_mandarin_command_and_transcript_only_cannot_start_an_action(session):
    async def run():
        t, _, _ = await ask(session, *transcript("帮我调音量"), call("volume_set", spoken_language="zh"))
        assert t.info["live_blocked"] and "幫我調下音量" in t.info["reply_text"]
        t, _, _ = await ask(
            session, *transcript("三十"), call("volume_set", percent=30, spoken_language="zh")
        )
        assert t.info["live_blocked"] and not t.info.get("live_tools")
        await ask(session, *transcript("幫我計時"), call())
        t, _, _ = await ask(session, *transcript("三分钟"), *transcript("好呀", "model"), IDLE)
        assert not t.info.get("live_tools") and not timers(session)

    asyncio.run(run())


def test_spoken_question_alone_does_not_authorize_mandarin_slot(session):
    async def run():
        t, _, _ = await ask(session, *transcript("帮我计时"), *transcript("要計幾耐呀？", "model"))
        assert t.info["ask"] == "duration"
        t, _, _ = await ask(session, *transcript("三分钟"), call(duration=180, spoken_language="zh"))
        assert t.info["live_blocked"] and not timers(session)

    asyncio.run(run())


@pytest.mark.parametrize(
    "tool,args",
    [
        ("timer_cancel", {}),
        ("volume_set", {"percent": 30}),
        ("history_search", {"query": "三分钟"}),
        ("memory_update", {"op": "save", "scope": "short", "content": "三分钟"}),
        ("delegate", {"task": "三分钟"}),
    ],
)
def test_mandarin_followup_cannot_switch_tools(session, tool, args):
    async def run():
        session.config.memory.enabled = True
        session.responder.catman = SimpleNamespace(post=lambda task: pytest.fail("unexpected delegation"))
        await ask(session, *transcript("幫我計時"), call())
        t, _, _ = await ask(session, *transcript("三分钟"), call(tool, spoken_language="zh", **args))
        assert t.info["live_blocked"] and not t.info.get("live_tools")

    asyncio.run(run())


def test_mandarin_slot_preserves_previous_values_and_rejects_free_text(session):
    async def run():
        path = session.responder.ctx.cfg.rules_dir / "site.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "intents:\n"
            "  - name: fan.run\n"
            "    slots: {room: room, length: duration, speed: number}\n"
            "    action: builtin.time\n"
            "  - {name: fan.label, slots: {label: text}, action: builtin.time}\n",
            "utf-8",
        )
        await ask(session, *transcript("幫我開客廳風扇"), call("fan_run", room="客廳"))
        t, _, _ = await ask(
            session, *transcript("三分钟"), call("fan_run", room="廚房", length=180, spoken_language="zh")
        )
        assert t.info["ask"] == "length" and t.info["slots"] == {"room": "客廳"}
        t, _, _ = await ask(session, *transcript("三分钟"), call("fan_run", length=180, spoken_language="zh"))
        assert t.info["ask"] == "speed" and t.info["slots"] == {"room": "客廳", "length": 180}
        t, _, _ = await ask(session, *transcript("二"), call("fan_run", speed=2, spoken_language="zh"))
        assert t.info["action_ok"] and t.info["slots"] == {"room": "客廳", "length": 180, "speed": 2}
        await ask(session, *transcript("幫部風扇改名"), call("fan_label"))
        t, _, _ = await ask(
            session, *transcript("帮我关灯"), call("fan_label", label="帮我关灯", spoken_language="zh")
        )
        assert t.info["live_blocked"] and not t.info.get("live_tools")

    asyncio.run(run())


def test_tool_chain_deduplicates_calls_and_summarizes(session):
    async def run():
        t, audio, result = await ask(
            session,
            *transcript("而家幾點，順便講埋今日幾號。"),
            call("time_now", "a", more=True),
            call("time_now", "a", more=True),
            call("time_now", "b", more=True),
            call("date_today", "c", more=False),
            *transcript("而家十二點半，今日二月九號。", "model"),
            IDLE,
        )
        assert result.ok and len(audio) == 1 and "二月九號" in audio[0][0]
        assert [x["call_id"] for x in results(session)] == ["a", "b", "c"]
        assert [x["name"] for x in t.info["live_tools"]] == ["time.now", "date.today"]
        assert all(not x["result"]["spoken"] for x in results(session))

    asyncio.run(run())


@pytest.mark.parametrize("finish", [IDLE, LiveError("lost")])
def test_missing_tool_summary_reports_completed_actions_once(session, finish):
    t, audio, result = asyncio.run(
        ask(
            session,
            *transcript("今日幾號，順便話我知而家幾點。"),
            call("date_today", "1", more=True),
            call("date_today", "2", more=True),
            call("time_now", "3"),
            finish,
        )
    )
    assert not timers(session) and len(t.info["live_tools"]) == 2
    assert len(audio) == 1 and audio[0][0].count("2月9號") == 1 and "十二點半" in audio[0][0]
    assert result.ok == (finish == IDLE)
    assert ("未確認" in audio[0][0]) == (finish != IDLE)


def test_transcript_streaming_and_speak_fallback(session):
    async def run():
        first_audio = asyncio.Event()

        async def on_speak(text, progress):
            assert "臨時" not in text
            first_audio.set()

        async def next_delta():
            # 首句已开始合成，第二句才到。
            await asyncio.wait_for(first_audio.wait(), 0.5)
            return speech("你可以用廣東話講，我想飲水。")

        u = transcript("我想喝水。")
        t, audio, res = await ask(
            session,
            u[0],
            event("output.transcript.delta", transcript_id="user", text="臨時", transcription_type="interim"),
            *u[1:],
            *transcript("你可以用廣東話講，", "model"),
            next_delta,
            speak=on_speak,
        )
        assert res.followup and t.info["intent"] == "teach" and t.info["asr_text"] == "我想喝水。"
        assert [s for s, _ in audio] == ["你可以用廣東話講，", "我想飲水。"]
        assert not timers(session)

    asyncio.run(run())


def test_reuse_clock_and_timer_examples_only_when_model_is_teaching(session):
    async def run():
        t, words, result = await ask(
            session,
            *transcript("帮我计时 10 分钟。"),
            *transcript("可以用廣東話同我講", "model"),
            *transcript("多餘嘅補充。", "model"),
            IDLE,
        )
        assert result.followup and t.info["intent"] == "teach"
        assert "幫我計十分鐘" in words[0][0] and not t.info.get("live_tools") and not timers(session)
        t, words, _ = await ask(session, *transcript("现在几点了？"), speech("你可以話而家幾點呀？"), IDLE)
        assert "廣東話可以講「而家幾點呀」" in words[0][0] and not t.info.get("live_tools")
        t, words, _ = await ask(session, *transcript("唔該幫我計五分鐘呀"), call(duration=300))
        assert "多餘" not in str(words) and not timers(session)
        await approve(session)
        assert timers(session) == [300]

    asyncio.run(run())


def test_model_only_short_answer_and_empty_turn(session):
    async def run():
        t, audio, res = await ask(session, *transcript("你好"), *transcript("你好呀", "model"), IDLE)
        assert audio == [("你好呀", False)] and res.ok and t.info["reply_source"] == "live_transcript"
        t, audio, res = await ask(session, IDLE)
        assert audio == [(UNCLEAR, False)] and res.followup

    asyncio.run(run())


def test_progress_is_once_and_does_not_hide_real_answer(session):
    async def run():
        session.config.progress_after = 0.01
        played = asyncio.Event()

        async def on_speak(text, progress):
            if progress:
                played.set()

        async def slow():
            await asyncio.wait_for(played.wait(), 0.5)
            return call("time_now")

        t, audio, res = await ask(session, *transcript("幾點？"), slow, speak=on_speak)
        assert audio[0] == (PROGRESS, True) and len(audio) == 2 and "十二點半" in audio[1][0]
        assert res.ok and PROGRESS not in t.info["reply_text"]

    asyncio.run(run())


def test_progress_synthesis_does_not_delay_answer(session):
    async def run():
        session.config.progress_after = 0.01
        started, cancelled = asyncio.Event(), asyncio.Event()

        async def on_speak(text, progress):
            if progress:
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()

        async def wait_for_progress():
            await started.wait()
            return call("date_today")

        _, audio, res = await ask(session, *transcript("幾號？"), wait_for_progress, speak=on_speak)
        assert res.ok and cancelled.is_set() and "今日" in audio[-1][0]

    asyncio.run(run())


def test_tool_allowlist_modes_invalid_values_and_limit(session):
    async def run():
        r, rs = session.responder, session.rules
        _, tools = setup(r, rs)
        assert "delegate" not in [t["name"] for t in tools]
        for name in ("timer_set", "volume_set"):
            action = next(t for t in tools if t["name"] == name)
            assert action["parameters"]["required"] == ["spoken_language", "request_kind"]
        for event_ in [
            call("unknown"),
            call("delegate", task="test"),
            call(duration="invalid"),
            call(duration=[300]),
            call(duration=True),
            call(duration=300, extra=True),
            call(duration=300, more="false"),
        ]:
            t = make_turn(info={"asr_text": "幫我計五分鐘"})
            assert not (await LiveTools(r, rs, t).call(event_)).result["ok"]
            assert not timers(session)
        session.config.mode = "tutor"
        assert [tool["name"] for tool in setup(r, rs)[1]] == ["speak"]
        t = make_turn(info={"asr_text": "幫我計五分鐘"})
        assert not (await LiveTools(r, rs, t).call(call(duration=300))).result["ok"]
        assert not timers(session)
        session.config.mode = "assistant"
        session.config.max_tool_calls = 1
        guard = LiveTools(r, rs, make_turn(info={"asr_text": "帮我计时五分钟"}))
        assert (await guard.call(call(duration=300, spoken_language="zh"))).result["ok"]
        assert await guard.call(call(duration=300)) is None
        with pytest.raises(LiveError, match="limit"):
            await guard.call(call("timer_cancel", "2"))
        assert guard.proposal and not timers(session)

    asyncio.run(run())


@pytest.mark.parametrize(
    "args,heard,forced",
    [
        ({}, "", False),
        ({}, "幫我計五分鐘", True),
        ({"request_kind": "uncertain"}, "幫我計五分鐘", False),
        ({"spoken_language": "unknown"}, "幫我計五分鐘", False),
        ({"spoken_language": "other"}, "please", False),
        ({"spoken_language": None}, "幫我計五分鐘", False),
        ({"request_kind": None}, "幫我計五分鐘", False),
    ],
)
def test_uncertain_audio_denied(session, args, heard, forced):
    t, _, _ = asyncio.run(
        ask(session, *transcript(heard), call(duration=300, **args), turn=make_turn(forced_end=forced))
    )
    assert t.info["live_blocked"] and not timers(session)


def test_rotation_silently_seeds_bounded_history_and_hot_reload(session):
    async def run():
        session.config.max_turns = 4
        for i in range(5):
            await ask(session, *transcript(f"問題{i}"), *transcript(f"回覆{i}", "model"), IDLE)
        assert len(session.socket.created) == 2
        seed = session.socket.created[-1][2]
        assert "問題0" in seed and "問題1" in seed and "回覆3" in seed and "問題4" not in seed
        path = session.responder.ctx.cfg.rules_dir / "site.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("intents: [{name: extra.now, action: builtin.time}]", "utf-8")
        await ask(session, *transcript("再問"), call("extra_now"))
        assert "extra_now" in {d["name"] for d in session.socket.created[-1][1]}
        assert len(session.socket.created) == 3
        await session.close()
        assert not session.history and not session.socket.connected

    asyncio.run(run())


def test_default_keeps_one_connection_until_server_requests_reconnect(session):
    async def run():
        assert session.config.max_turns == 0
        for i in range(41):
            await ask(session, *transcript(f"問題{i:02d}"), *transcript("答", "model"), IDLE)
        assert len(session.socket.created) == 1 and session.turns == 41
        assert len(session.history) == 32
        await ask(
            session,
            *transcript("繼續"),
            event("interaction.requires_reconnection"),
            *transcript("得呀", "model"),
            IDLE,
        )
        assert session.reconnect and len(session.socket.created) == 1
        await ask(session, *transcript("下一句"), *transcript("好", "model"), IDLE)
        assert len(session.socket.created) == 2
        rows = json.loads(session.socket.created[-1][2].split("\n", 1)[1])
        assert len(rows) == 32 and rows[0]["user"] == "問題10" and rows[-1]["user"] == "繼續"

    asyncio.run(run())


def test_history_survives_multiple_rotations_and_bounds_oldest_turns(session):
    async def run():
        session.config.max_turns = 8  # 兼容显式指定轮数的旧配置
        for i in range(41):
            await ask(session, *transcript(f"問題{i:02d}"), *transcript(f"答案{i:02d}", "model"), IDLE)
        assert len(session.socket.created) == 6
        for i, (_, _, seed) in enumerate(session.socket.created[1:], 1):
            rows = json.loads(seed.split("\n", 1)[1])
            assert rows == [
                {"user": f"問題{k:02d}", "assistant": f"答案{k:02d}"}
                for k in range(max(0, 8 * i - 32), 8 * i)
            ]
        assert len(session.history) == 32
        assert len(session.socket.inputs) == 41 * 3  # 重连时没有重新发送上轮录音

    asyncio.run(run())


def test_history_budget_counts_serialized_text_and_keeps_whole_records(session):
    session.config.history_chars = 1024
    for i in range(8):
        session.history.append({"user": str(i) + '"\n' * 50, "assistant": "答" * 100})
    seed = session._history_seed()
    assert len(seed) <= 1024
    assert json.loads(seed.split("\n", 1)[1]) == list(session.history)[-3:]


def test_reconnect_does_not_forget_confirmed_actions_or_replay_them(session):
    async def run():
        await ask(session, *transcript("幫我計五分鐘呀"), call(duration=300), IDLE)
        await approve(session)
        session.reconnect = True
        session.socket.failure = LiveBusy("retry in 2s")
        _, _, result = await ask(session)
        assert not result.ok
        session.socket.failure = None
        session.retry_at = 0
        await ask(session, *transcript("頭先做咗咩"), *transcript("計緊時", "model"), IDLE)
        rows = json.loads(session.socket.created[-1][2].split("\n", 1)[1])
        assert len(rows) == 1 and rows[0]["actions"] == [{"name": "timer.set", "ok": True}]
        assert "五分鐘" in rows[0]["assistant"] and timers(session) == [300]

    asyncio.run(run())


def test_can_disable_transfer_without_losing_live_slot_followup(session):
    async def run():
        session.config.history_turns = 0
        await ask(session, *transcript("幫我計時"), call(), IDLE)
        await ask(session, *transcript("三分鐘"), call(duration=180), IDLE)
        await approve(session)
        assert timers(session) == [180]
        session.reconnect = True
        await ask(session, *transcript("你好"), *transcript("你好！", "model"), IDLE)
        assert session.socket.created[-1][2] == ""

    asyncio.run(run())


def test_busy_backoff_no_repeated_connections(session, caplog):
    async def run():
        session.socket.failure = LiveBusy("secret retry in 10h")
        t, audio, res = await ask(session)
        assert not res.ok and audio == [(BUSY, False)] and 35999 <= t.info["live_retry_seconds"] <= 36000
        await ask(session)
        assert not session.socket.inputs and len(session.socket.created) == 1
        session.retry_at = time.monotonic() - 1
        session.socket.failure = None
        _, audio, res = await ask(session, *transcript("你好"), *transcript("你好呀！", "model"), IDLE)
        assert res.ok and len(session.socket.created) == 2 and "secret" not in caplog.text

    asyncio.run(run())


def test_timeout_disconnect_and_no_sensitive_errors(session, caplog):
    async def run():
        session.config.response_timeout = 0.05
        t, audio, res = await ask(session)
        assert not res.ok and t.info["route_flags"] == ["llm_timeout"] and audio == [(UNAVAILABLE, False)]
        t, audio, res = await ask(session, RuntimeError("proxy:password"))
        assert not res.ok and "password" not in caplog.text + str(res) + json.dumps(t.info)
        assert not session.socket.connected

    asyncio.run(run())


def test_disconnect_after_action_never_retries_and_still_speaks(session):
    async def run():
        send = session.socket.send

        async def drop_response(kind, **fields):
            if kind == "function_result":
                raise RuntimeError("disconnected")
            await send(kind, **fields)

        _, audio, res = await ask(session, *transcript("幫我計五分鐘"), call(duration=300))
        assert not timers(session)
        session.socket.send = drop_response
        _, audio, res = await approve(session)
        assert res.ok and audio == [("好，五分鐘後叫你。", False)] and session.reconnect
        session.socket.send = send
        await ask(session, *transcript("幾點？"), call("time_now"))
        assert timers(session) == [300] and len(session.socket.created) == 2

    asyncio.run(run())


def test_worker_standby_ignores_late_events_and_times_out(session):
    worker = LiveWorker(session)
    try:
        worker.feed(make_turn(), None)
        session.socket.events.append(IDLE)
        assert worker.wait_for_job(lambda: "start") == "start"
        worker.feed(make_turn(2), None)
        assert len(session.socket.created) == 1 and not session.socket.inputs
        session.socket.events.append(call(duration=300))
        assert worker.wait_for_job(lambda: session.socket.closed.wait(2))
        assert not timers(session) and not session.socket.connected
        session.socket.closed.clear()
        worker.feed(make_turn(3), None)
        session.config.idle_seconds = 0.02
        assert worker.wait_for_job(lambda: session.socket.closed.wait(2))
        assert not session.socket.connected and not session.history
    finally:
        worker.close(shutdown=True)


@pytest.mark.parametrize("expired", [True, False])
def test_standby_transport_loss_keeps_context_only_until_idle_deadline(session, expired):
    worker = LiveWorker(session)
    try:
        worker.feed(make_turn(), None)
        session.history.append({"user": "查天氣", "assistant": "邊日呀？"})
        session.config.idle_seconds = 0.02 if expired else 2
        session.socket.events.append(event("interaction.requires_reconnection"))

        def next_job():
            assert session.socket.closed.wait(1)
            if expired:
                time.sleep(0.08)
            return "start"

        assert worker.wait_for_job(next_job) == "start"
        assert not session.socket.connected and len(session.socket.created) == 1
        worker.feed(make_turn(2), None)
        assert ("查天氣" in session.socket.created[1][2]) == (not expired)
    finally:
        worker.close(shutdown=True)


def test_cancel_during_model_answer_keeps_interruption_boundary(session):
    worker = LiveWorker(session)
    t = make_turn()
    got = threading.Event()

    async def synth(text, progress):
        got.set()
        await asyncio.Event().wait()

    session.socket.events.extend([*transcript("你好"), *transcript("第一句。", "model")])

    def run():
        worker.feed(t, None)
        worker.respond(t, synth)

    th = threading.Thread(target=run, daemon=True)
    th.start()
    try:
        assert got.wait(2)
        t.cancelled.set()
        worker.cancel(t)
        th.join(2)
        assert not th.is_alive() and session.socket.connected
        session.socket.events.extend(
            [
                event("output.interrupted"),
                call("timer_set", duration=300),
                *transcript("舊答案", "model"),
                *transcript("而家幾點？"),
                call("time_now"),
            ]
        )
        new = make_turn(2, barge_in=True)
        worker.feed(new, None)
        out = []

        async def speak(text, progress):
            out.append(text)

        assert worker.respond(new, speak).ok
        assert "十二點半" in out[0] and "舊答案" not in str(out) and not timers(session)
        assert len(session.socket.created) == 1
    finally:
        worker.close(shutdown=True)


def test_prompt_plays_while_audio_is_pending(session):
    async def run():
        session.config.progress_after = 0.01
        ready = asyncio.Event()
        heard = []

        async def play(text, progress):
            if progress:
                ready.set()
            else:
                await ready.wait()
            heard.append(text)

        _, _, result = await ask(session, *transcript("而家幾點"), call("time_now"), speak=play)
        assert result.ok and heard[0] == PROGRESS and "十二點半" in heard[1]

    asyncio.run(run())


def test_no_prompt_during_streaming_audio(session):
    async def run():
        session.config.progress_after = 0.01
        turn = make_turn()

        async def play(text, progress):
            turn.info["live_audio_started"] = True
            await asyncio.sleep(0.035)

        _, spoken, result = await ask(
            session, *transcript("而家幾點"), call("time_now"), speak=play, turn=turn
        )
        assert result.ok and len(spoken) == 1 and not spoken[0][1]

    asyncio.run(run())


def test_cancelled_tool_and_unknown_language_do_not_delegate(session):
    from types import SimpleNamespace

    r, rs = session.responder, session.rules
    posted = []
    r.catman = SimpleNamespace(post=posted.append)
    assert "delegate" in {t["name"] for t in setup(r, rs)[1]}

    async def run():
        for lang in ("zh", "other", "unknown", "yue"):
            t = make_turn(info={"asr_text": "幫我寫個清單"})
            if lang == "yue":
                t.cancelled.set()
            await LiveTools(r, rs, t).call(call("delegate", task="test", spoken_language=lang))
        assert not posted
        _, audio, reply = await ask(session, *transcript("幫我寫個清單"), call("delegate", task="test"))
        assert reply.followup and "test" in audio[0][0] and not posted
        await approve(session)
        assert posted == ["test"]

    asyncio.run(run())


def test_real_tool_runs_in_background_and_gets_one_reassurance(session):
    from catman_io.actions import ActionResult

    release = threading.Event()

    def handler(intent, ctx):
        if not release.wait(0.7):
            return ActionResult(say="等唔切。", ok=False)
        return ActionResult(say="搵到喇。")

    async def run():
        session.config.progress_after = 0.015
        session.responder.registry.register("builtin.time", handler)

        async def speak(text, progress):
            if progress:
                release.set()

        t, spoken, res = await ask(session, *transcript("幾點呀"), call("time_now"), speak=speak)
        assert res.ok and spoken == [(PROGRESS, True), ("搵到喇。", False)]
        assert t.info["action_ok"]

    asyncio.run(run())
