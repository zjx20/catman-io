"""二次确认覆盖规则、追问、文字大模型、现场规则和 Live 的工具边界。"""

import asyncio

import pytest

from catman_io.actions.confirmation import DECLINED, NOT_CONFIRMED
from catman_io.asr import Transcript
from catman_io.config import Config
from catman_io.dialog import Turn
from catman_io.intent import Intent
from catman_io.journal import build_record
from catman_io.responder import build_responder
from catman_io.stream.session import LiveSession
from tests.test_live import (
    IDLE,
    FakeSocket,
    approve,
    ask,
    call,
    make_turn,
    results,
    speech,
    timers,
    transcript,
)
from tests.test_responder import FakeCatman, FakeLLM, make, run, write_site

REQUEST = "幫我計五分鐘"
PROMPT = "要幫你計五分鐘，確認開始嗎？"


def answer(r, text="確認", *, language="yue", gen=2, **fields):
    turn = Turn(str(gen), gen, **{"followup": True, **fields})
    spoken = []
    result = r.respond(turn, Transcript(text, language=language), lambda s: spoken.append(s) or True)
    return turn, spoken, result


def test_timer_uses_snapshot_starts_on_confirmation_and_cannot_replay(tmp_path):
    r, ctx = make(tmp_path)
    first, spoken, result = run(r, REQUEST)
    assert result.followup and spoken == [PROMPT] and not ctx.timers.pending()
    assert build_record(first, "ok")["confirmation"] == "pending"
    assert "action_ok" not in first.info and "action" not in first.info
    first.info["slots"]["duration"] = 999  # 日志不能篡改待执行的参数
    ctx.clock = lambda: 55
    second, spoken, result = answer(r, "好呀！")
    assert spoken == ["好，五分鐘後叫你。"] and not result.followup
    assert second.info["confirmation"] == "confirmed" and second.info["action_ok"]
    answer(r, gen=3)
    assert [(t.seconds, t.due) for t in ctx.timers.pending()] == [(300, 355)]


@pytest.mark.parametrize("text", ["唔使啦", "唔好", "取消", "算喇", "不要", "唔係", "不确认"])
def test_decline_does_not_cancel_an_existing_timer(tmp_path, text):
    r, ctx = make(tmp_path)
    original = ctx.timers.add(50, 120)
    run(r, REQUEST)
    turn, spoken, result = answer(r, text)
    assert turn.info["confirmation"] == "declined" and spoken == [DECLINED]
    assert not result.followup and "action_ok" not in turn.info
    answer(r, gen=3)
    assert ctx.timers.pending() == [original]


@pytest.mark.parametrize(
    "text", ["嗯", "好似係", "好，但係唔好做", "確認點講", "好唔好", "確認取消", "小貓人確認"]
)
def test_ambiguous_or_embedded_yes_does_not_count(tmp_path, text):
    r, ctx = make(tmp_path)
    run(r, REQUEST)
    answer(r, text)
    assert r.confirmation is None
    answer(r, gen=3)
    assert not ctx.timers.pending()


@pytest.mark.parametrize(
    "fields",
    [
        {"followup": False},
        {"t_wake": 51},
        {"barge_in": True},
        {"reprompted": True},
        {"gen": 3},
        {"forced_end": True},
        {"kind": "alarm"},
    ],
)
def test_confirmation_only_valid_on_next_uninterrupted_followup(tmp_path, fields):
    r, ctx = make(tmp_path)
    run(r, REQUEST)
    t, _, _ = answer(r, **fields)
    assert t.info["confirmation"] == "invalid" and not r.confirmation and not ctx.timers.pending()


@pytest.mark.parametrize("reason", ["expired", "cancelled", "reload", "stop", "failed_speech", "no_window"])
def test_cannot_resume_an_invalidated_request(tmp_path, reason):
    r, ctx = make(tmp_path)
    if reason == "no_window":
        r.cfg.dialog.followup_question_seconds = 0
    if reason == "failed_speech":
        first = Turn("1", 1)
        assert not r.respond(first, Transcript(REQUEST), lambda s: False).ok
    else:
        first, _, _ = run(r, REQUEST)
    if reason == "expired":
        ctx.clock = lambda: 100
    elif reason == "cancelled":
        first.cancelled.set()
    elif reason == "reload":
        write_site(tmp_path, "intents: []\n")
    elif reason == "stop":
        r.cancel()
    elif reason in ("failed_speech", "no_window"):
        assert r.confirmation is None
    answer(r)
    assert not ctx.timers.pending() and not r.confirmation


def test_repeat_question_correction_and_switching_topic(tmp_path):
    r, ctx = make(tmp_path)
    run(r, REQUEST)
    _, spoken, result = answer(r, "咩話？")
    assert spoken == [PROMPT] and result.followup
    _, spoken, result = answer(r, "唔系，改做三分钟。", gen=3)
    assert spoken == ["要幫你計三分鐘，確認開始嗎？"] and result.followup
    t, spoken, _ = answer(r, "而家幾點呀", gen=4)
    assert t.info["intent"] == "time.now" and spoken[0].startswith("而家")
    assert not r.confirmation
    answer(r, gen=5)
    assert not ctx.timers.pending()


@pytest.mark.parametrize(
    ("text", "seconds"),
    [("改造三分钟。", 180), ("唔係，係兩個字", 600), ("1.5 分钟", 90), ("三分鐘", 180)],
)
def test_correction_always_needs_its_own_confirmation(tmp_path, text, seconds):
    r, ctx = make(tmp_path)
    r.cfg.asr.backend = "remote"
    run(r, REQUEST)
    t, _, result = answer(r, text, language="zh")
    assert result.followup and t.info["confirmation"] == "pending" and not ctx.timers.pending()
    assert t.info["slots"] == {"duration": seconds}
    answer(r, "确认。", gen=3, language="en")  # 短句被 SenseVoice 误标为英语
    assert [a.seconds for a in ctx.timers.pending()] == [seconds]


def test_decimal_does_not_lose_its_point_or_allow_uncertain_lid(tmp_path):
    r, ctx = make(tmp_path)
    _, spoken, _ = run(r, "幫我計1.5分鐘。")
    assert spoken == ["要幫你計九十秒，確認開始嗎？"]
    answer(r, "好", language="unknown")
    assert not ctx.timers.pending()


def test_cancel_names_scope_and_cannot_apply_to_different_timers(tmp_path):
    r, ctx = make(tmp_path)
    t, spoken, _ = run(r, "取消計時器")
    assert not r.confirmation and spoken == ["而家冇計時緊。"]
    ctx.timers.add(50, 300)
    _, spoken, _ = run(r, "取消計時器")
    assert "五分鐘" in spoken[0] and len(ctx.timers.pending()) == 1
    ctx.timers.add(50, 120)
    answer(r)
    assert len(ctx.timers.pending()) == 2
    _, spoken, _ = run(r, "取消晒計時器", gen=3)
    assert "全部2個" in spoken[0] and len(ctx.timers.pending()) == 2
    answer(r, "確認取消", gen=4)
    assert not ctx.timers.pending()


def test_volume_clamped_value_and_correction(tmp_path):
    r, ctx = make(tmp_path)
    _, spoken, _ = run(r, "音量去到0%")
    assert "百分之五" in spoken[0] and ctx.speaker.volume == 0.8
    _, spoken, _ = answer(r, "改成百分之三十五")
    assert "百分之三十五" in spoken[0] and ctx.speaker.volume == 0.8
    answer(r, "可以", gen=3)
    assert ctx.speaker.volume == 0.35
    run(r, "音量最大", gen=4)
    assert "百分之一百" in r.confirmation.prompt
    answer(r, "唔使", gen=5)
    assert ctx.speaker.volume == 0.35
    _, spoken, _ = run(r, "音量調到百分之三十", gen=6)
    assert "百分之三十" in spoken[0] and ctx.speaker.volume == 0.35
    answer(r, gen=7)
    assert ctx.speaker.volume == 0.30


@pytest.mark.parametrize(
    "text", ["而家幾點", "今日幾號", "你有咩功能", "再講一次", "停", "靜音", "大聲啲", "細聲啲"]
)
def test_low_risk_skills_stay_immediate(tmp_path, text):
    r, _ = make(tmp_path)
    t, _, _ = run(r, text)
    assert not r.confirmation and t.info["action_ok"] and "confirmation" not in t.info


def test_delegation_requires_its_own_confirmation_and_cannot_replay(tmp_path):
    catman = FakeCatman()
    intent = Intent("delegate", {"task": "幫我寄信"}, tier="llm")
    r, _ = make(tmp_path, llm=FakeLLM(intent), catman=catman)
    _, spoken, _ = run(r, "寄封信")
    assert "幫我寄信" in spoken[0] and not catman.posted
    answer(r, "唔使")
    assert not catman.posted
    run(r, "寄封信", gen=3)
    answer(r, gen=4)
    answer(r, gen=5)
    assert catman.posted == ["幫我寄信"]


@pytest.mark.parametrize(
    ("method", "opt_in", "ask_first"),
    [("GET", False, False), ("GET", True, True), ("POST", False, True), ("DELETE", False, True)],
)
def test_http_confirmation_policy_does_not_read_secrets(tmp_path, method, opt_in, ask_first):
    write_site(
        tmp_path,
        f"""
intents:
  - name: lights
    description: 調校燈光
    slots: {{room: room}}
    patterns: ["^開{{room}}燈$"]
    action:
      type: http
      method: {method}
      confirm: {str(opt_in).lower()}
      url: https://private.example/secret
      headers: {{X-Key: secret}}
    say: 搞掂
""",
    )
    r, ctx = make(tmp_path)
    sent = []
    ctx.http = lambda *args: sent.append(args[0]) or (200, b"{}")
    _, spoken, result = run(r, "開客廳燈")
    assert "secret" not in str(spoken)
    if ask_first:
        assert not sent and result.followup and "客廳" in spoken[0]
        answer(r)
    assert sent == [method] and not r.confirmation


@pytest.fixture
def live(tmp_path):
    cfg = Config(data_dir=str(tmp_path))
    cfg.live.enabled = True
    cfg.live.response_timeout = 0.5
    return LiveSession(build_responder(cfg), FakeSocket())


@pytest.mark.parametrize(
    ("heard", "response"),
    [
        ("確認", call("confirm_action", accept=True, duration=600)),
        ("確認", call("confirm_action", accept=1)),
        ("確認", call("confirm_action", accept=False)),
        ("確認", call("confirm_action", accept=True, more=True)),
        ("確認", call("confirm_action", accept=True, request_kind="practice")),
        ("確認", call("confirm_action", accept=True, spoken_language="unknown")),
        ("確認", {**call("confirm_action", accept=True), "input_incomplete": True}),
        ("確認", call(duration=300)),
        ("確認", speech("好，五分鐘後叫你。", "chat", "yue")),
        ("唔使", call("confirm_action", accept=True)),
        ("嗯", call("confirm_action", accept=True)),
        ("幫我改做十分鐘", call("confirm_action", accept=True)),
        ("確認點講呀", call("confirm_action", accept=True)),
    ],
)
def test_live_needs_matching_tool_and_complete_affirmative(live, heard, response):
    async def check():
        await ask(live, *transcript(REQUEST), call(duration=300))
        t, spoken, _ = await ask(live, *transcript(heard), response)
        assert t.info["confirmation"] == ("declined" if heard == "唔使" else "invalid")
        assert "五分鐘後叫你" not in str(spoken) and "action_ok" not in t.info
        assert not live.confirmation and not timers(live)
        await ask(live, *transcript("確認"), call("confirm_action", accept=True))
        assert not timers(live)

    asyncio.run(check())


@pytest.mark.parametrize("reason", ["cancel", "wake", "barge", "forced", "reconnect", "rejected", "tts"])
def test_live_confirmation_cannot_cross_turn_boundaries(live, reason):
    async def check():
        first = make_turn()
        if reason == "tts":
            first.info["live_tts_failed"] = True
        await ask(live, *transcript(REQUEST), call(duration=300), turn=first)
        second = make_turn(2, followup=True)
        if reason == "cancel":
            first.cancelled.set()
        elif reason == "wake":
            second.t_wake = 123
        elif reason == "barge":
            second.barge_in = True
        elif reason == "forced":
            second.forced_end = True
        elif reason == "reconnect":
            await live.close(reset=False)
            assert PROMPT not in live._history_seed()
        elif reason == "rejected":
            await ask(live, *transcript("算喇"), call("confirm_action", accept=False))
            second = make_turn(3, followup=True)
        await ask(live, *transcript("確認"), call("confirm_action", accept=True), turn=second)
        assert not timers(live) and not live.confirmation

    asyncio.run(check())


def test_live_native_answer_cannot_claim_success_without_tool(live):
    async def check():
        await ask(live, *transcript(REQUEST), call(duration=300))
        t, spoken, _ = await ask(live, *transcript("確認"), *transcript("好，五分鐘後叫你。", "model"), IDLE)
        assert spoken == [(NOT_CONFIRMED, False)] and t.info["confirmation"] == "invalid"
        assert not timers(live)

    asyncio.run(check())


def test_live_repeat_correction_and_confirmation_are_separate_turns(live):
    async def check():
        await ask(live, *transcript(REQUEST), call(duration=300))
        _, spoken, _ = await ask(live, *transcript("再講一次"), call("repeat"))
        assert spoken == [(PROMPT, False)]
        t, spoken, _ = await ask(live, *transcript("唔系，改为3分钟。"), call(duration=180))
        assert spoken == [("要幫你計三分鐘，確認開始嗎？", False)]
        assert t.info["confirmation"] == "pending" and not timers(live)
        await approve(live, "确认", "zh")
        await ask(live, *transcript("確認"), call("confirm_action", accept=True))
        assert timers(live) == [180]

    asyncio.run(check())


def test_live_correction_and_tool_must_agree(live):
    async def check():
        await ask(live, *transcript(REQUEST), call(duration=300))
        t, _, _ = await ask(live, *transcript("改做三分鐘"), call(duration=600))
        assert t.info["confirmation"] == "invalid" and not live.confirmation and not timers(live)

    asyncio.run(check())


def test_live_batch_stops_at_confirmation_and_cannot_self_approve(live):
    async def check():
        _, spoken, _ = await ask(
            live,
            *transcript("而家幾點呀，再幫我計五分鐘"),
            call("time_now", "clock", more=True),
            call(duration=300, more=True),
            call("confirm_action", "same-turn", accept=True),
            IDLE,
        )
        assert spoken[0][0].startswith("而家") and spoken[-1] == (PROMPT, False)
        assert len(results(live)) == 2 and not timers(live)
        await ask(live, *transcript("而家幾點"), call("time_now"))
        assert not timers(live) and not live.confirmation

    asyncio.run(check())
