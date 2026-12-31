import pytest

from catman_io.actions import ActionContext, default_registry
from catman_io.actions.timers import TimerService
from catman_io.brain.catman import CatmanError
from catman_io.config import Config
from catman_io.dialog import Turn
from catman_io.intent import Intent, rule_store
from catman_io.intent.llm import CHAT, DELEGATE
from catman_io.intent.router import IntentRouter
from catman_io.journal import Journal
from catman_io.responder import (
    BRAIN_ERROR_PHRASE,
    DELEGATED_PHRASE,
    NO_BRAIN_PHRASE,
    NO_CATMAN_PHRASE,
    IntentResponder,
)
from tests.test_pipeline import FakeASR  # noqa: F401  (确保 tests 可作为包导入)


class FakeLLM:
    def __init__(self, intent=None, error=None):
        self.intent, self.error = intent, error

    def recognize(self, text):
        if self.error:
            raise self.error
        return self.intent


class FakeBrain:
    def __init__(self, chunks=("你好，", "我係貓人。", "有乜可以幫你"), error=None):
        self.chunks, self.error, self.cancelled, self.calls = chunks, error, 0, []

    def chat(self, text, *, session="default"):
        self.calls.append((text, session))
        if self.error:
            raise self.error
        yield from self.chunks

    def cancel(self):
        self.cancelled += 1


class FakeCatman:
    def __init__(self, fail=False):
        self.posted, self.fail = [], fail

    def post(self, text):
        if self.fail:
            raise CatmanError("down")
        self.posted.append(text)


class FakeSpeaker:
    volume = 0.8

    def stop(self):
        pass


def make(tmp_path, *, llm=None, brain=None, catman=None, answer_chat=False):
    cfg = Config.load(None)
    cfg.data_dir = str(tmp_path)
    cfg.intent.llm.answer_chat = answer_chat
    store = rule_store(cfg)
    router = IntentRouter(store, llm)
    clock = {"t": 50.0}
    ctx = ActionContext(
        cfg=cfg, timers=TimerService(), speaker=FakeSpeaker(), brain=brain, clock=lambda: clock["t"]
    )
    journal = Journal(tmp_path / "journal")
    r = IntentResponder(
        cfg,
        router,
        default_registry(),
        ctx,
        brain=brain,
        catman=catman,
        journal=journal,
        clock=lambda: clock["t"],
    )
    return r, ctx


def run(responder, text, transcript_text=None, *, gen=1, followup=False):
    from catman_io.asr import Transcript

    turn = Turn(id=f"t{gen}", gen=gen, followup=followup)
    spoken = []
    resp = responder.respond(turn, Transcript(transcript_text or text), lambda s: spoken.append(s) or True)
    return turn, spoken, resp


def approve(responder):
    proposal = responder.confirmation
    assert proposal
    turn, spoken, resp = run(responder, "確認", gen=proposal.gen + 1, followup=True)
    assert turn.info["confirmation"] == "confirmed" and responder.confirmation is None
    return turn, spoken, resp


def test_rule_hit_runs_action(tmp_path):
    r, ctx = make(tmp_path)
    turn, spoken, resp = run(r, "而家幾點呀")
    assert spoken and spoken[0].startswith("而家") and resp.ok and not resp.followup
    assert (
        turn.info["intent"] == "time.now"
        and turn.info["tier"] == "rule"
        and turn.info["action"] == "builtin.time"
    )
    assert (
        turn.info["action_ok"]
        and turn.info["reply_source"] == "rule"
        and ctx.state["last_reply"] == spoken[0]
    )
    assert turn.info["t_intent_done"] == 50.0 and turn.info["t_action_done"] == 50.0
    turn, spoken, resp = run(r, "計時三秒")
    assert resp.followup and spoken == ["要幫你計三秒，確認開始嗎？"] and not ctx.timers.pending()
    turn, spoken, resp = approve(r)
    assert spoken == ["好，三秒後叫你。"] and ctx.timers.pending()[0].seconds == 3
    turn, spoken, resp = run(r, "再講一次")
    assert spoken == ["好，三秒後叫你。"]
    turn, spoken, resp = run(r, "set個timer")
    assert resp.followup and "幾耐" in spoken[0]


def test_asked_slot_is_filled_by_the_next_utterance(tmp_path):
    """追问时长，补齐后仍需确认。答非所问或过期则丢弃追问。"""
    r, ctx = make(tmp_path)
    turn, spoken, resp = run(r, "幫我校個鬧鐘")
    assert spoken == ["要計幾耐呀？"] and resp.followup and turn.info["ask"] == "duration"
    assert ctx.state["pending"]["intent"] == "timer.set" and ctx.state["pending"]["slot"] == "duration"

    turn, spoken, resp = run(r, "三十分钟")  # 识别器给的是简体，归一化后再解析
    assert spoken == ["要幫你計半個鐘，確認開始嗎？"] and resp.followup and not ctx.timers.pending()
    assert turn.info["intent"] == "timer.set" and turn.info["tier"] == "followup"
    assert turn.info["slots"] == {"duration": 1800} and turn.info["route_flags"] == ["slot_filled"]
    _, spoken, resp = approve(r)
    assert spoken == ["好，半個鐘後叫你。"] and resp.ok and not resp.followup
    assert ctx.timers.pending()[0].seconds == 1800 and "pending" not in ctx.state

    # 答非所问：走正常路由，追问作废
    ctx.timers.cancel_all()
    run(r, "set個timer")
    turn, spoken, resp = run(r, "而家幾點呀")
    assert turn.info["intent"] == "time.now" and turn.info["tier"] == "rule" and "pending" not in ctx.state
    turn, spoken, resp = run(r, "十個字")
    assert turn.info["intent"] is None if "intent" in turn.info else True
    assert spoken == [NO_BRAIN_PHRASE] and not ctx.timers.pending()

    # 追问过期：30 秒后再答也不算
    run(r, "set個timer")
    ctx.state["pending"]["expires"] = r.clock() - 1
    turn, spoken, resp = run(r, "十個字")
    assert spoken == [NO_BRAIN_PHRASE] and not ctx.timers.pending() and "pending" not in ctx.state


def write_site(tmp_path, text):
    site = tmp_path / "intent" / "rules" / "site.yaml"
    site.parent.mkdir(parents=True, exist_ok=True)
    site.write_text(text, encoding="utf-8")


def test_question_survives_site_say_template_and_slot_is_filled(tmp_path):
    """现场规则给会追问的意图加了 say 但没写 ask：追问那句是类型的默认问法，答上来之后才念模板。"""
    write_site(
        tmp_path,
        "intents:\n"
        "  - name: timer.set\n"
        "    slots: {duration: duration}\n"
        "    patterns: ['^{polite}set個timer{tail}$', '^{polite}計時{duration}{tail}$']\n"
        "    action: builtin.timer\n"
        "    say: '收到，{duration}秒'\n",
    )
    r, ctx = make(tmp_path)
    turn, spoken, resp = run(r, "set個timer")
    assert spoken == ["幾耐呀？"] and resp.followup and turn.info["ask"] == "duration"
    turn, spoken, resp = run(r, "三十秒")
    assert resp.followup and "收到" not in spoken[0] and not ctx.timers.pending()
    turn, spoken, resp = approve(r)
    assert spoken == ["收到，30秒"] and turn.info["tier"] == "followup"
    assert ctx.timers.pending()[0].seconds == 30


def test_llm_intent_without_percent_asks_and_fills(tmp_path):
    r, ctx = make(tmp_path, llm=FakeLLM(Intent("volume.set", {}, 0.8, "llm", None, "raw")))
    turn, spoken, resp = run(r, "聲音調一調")
    assert spoken == ["調到幾多呀？"] and resp.followup and ctx.state["pending"]["slot"] == "percent"
    turn, spoken, resp = run(r, "三成")
    assert "百分之三十" in spoken[0] and ctx.speaker.volume == 0.8
    turn, spoken, resp = approve(r)
    assert spoken == ["音量30%。"] and turn.info["tier"] == "followup"
    assert turn.info["slots"] == {"percent": 30}
    run(r, "聲音調一調")
    turn, spoken, resp = run(r, "五十")  # 被问「幾多」可以只答数字
    assert resp.followup and ctx.speaker.volume == 0.3
    turn, spoken, resp = approve(r)
    assert spoken == ["音量50%。"] and turn.info["slots"] == {"percent": 50}


ALARM_SITE = (
    "intents:\n"
    "  - name: alarm.set\n"
    "    slots: {date: date, time: time}\n"
    "    patterns: ['^{polite}(?:{date})?(?:{time})?叫醒我{tail}$']\n"
    "    examples: ['叫醒我', '聽日七點叫醒我']\n"
    "    ask: {date: 邊日呀？, time: 幾點呀？}\n"
    "    action:\n"
    "      {type: http, method: POST, url: 'http://x/alarm', json: {date: '{date}', hour: '{time.hour}'}}\n"
    "    say: '好，{date}{time.hour}點叫你'\n"
)


def make_alarm(tmp_path):
    write_site(tmp_path, ALARM_SITE)
    r, ctx = make(tmp_path)
    posted = []
    ctx.http = lambda method, url, headers, body, timeout: posted.append(body) or (200, b"{}")
    return r, ctx, posted


def test_chained_questions_until_all_required_slots_are_filled(tmp_path):
    """http 技能缺两个必填槽位：按声明顺序一个个问，问完才发请求。"""
    import datetime as dt

    tomorrow = (dt.date.today() + dt.timedelta(days=1)).isoformat()
    r, ctx, posted = make_alarm(tmp_path)
    turn, spoken, resp = run(r, "叫醒我")
    assert spoken == ["邊日呀？"] and resp.followup and ctx.state["pending"]["slot"] == "date"
    turn, spoken, resp = run(r, "聽日")
    assert spoken == ["幾點呀？"] and resp.followup and turn.info["tier"] == "followup"
    assert ctx.state["pending"]["slot"] == "time" and ctx.state["pending"]["slots"] == {"date": tomorrow}
    assert posted == []
    turn, spoken, resp = run(r, "七點半")
    assert not posted and resp.followup and "7點30分" in spoken[0]
    turn, spoken, resp = approve(r)
    assert spoken == [f"好，{tomorrow}7點叫你"] and resp.ok and not resp.followup
    assert "pending" not in ctx.state and posted == [f'{{"date": "{tomorrow}", "hour": "7"}}'.encode()]


def test_one_answer_can_fill_several_slots(tmp_path):
    """问了 date，用户把 date 和 time 一口气讲晒：第二个不用再问。"""
    r, ctx, posted = make_alarm(tmp_path)
    run(r, "叫醒我")
    turn, spoken, resp = run(r, "聽日朝早七點半")
    assert not posted and resp.followup
    turn, spoken, resp = approve(r)
    assert spoken[0].startswith("好，") and not resp.followup and "pending" not in ctx.state
    assert turn.info["slots"]["time"] == {"hour": 7, "minute": 30, "period": "am"} and len(posted) == 1


def test_answering_a_different_missing_slot_still_counts(tmp_path):
    """问 date 却答了 time：收下 time，再问 date；答非所问一次就作废，已攒的槽位一起丢。"""
    r, ctx, posted = make_alarm(tmp_path)
    run(r, "叫醒我")
    turn, spoken, resp = run(r, "七點半")
    assert spoken == ["邊日呀？"] and turn.info["tier"] == "followup"
    assert "time" in ctx.state["pending"]["slots"] and ctx.state["pending"]["slot"] == "date"
    turn, spoken, resp = run(r, "唔知呀")
    assert spoken == [NO_BRAIN_PHRASE] and "pending" not in ctx.state
    turn, spoken, resp = run(r, "聽日")
    assert spoken == [NO_BRAIN_PHRASE] and posted == []


def test_action_may_ask_for_an_optional_slot_itself(tmp_path):
    """可选槽位注册表不问，但动作按运行时状态自己追问（ActionResult.ask）时，答话照样填得上。"""
    from catman_io.actions import ActionResult

    write_site(
        tmp_path,
        "intents:\n  - name: remind\n    slots: {when: 'date?'}\n    patterns: ['^提我$']\n"
        "    action: test.remind\n",
    )
    r, ctx = make(tmp_path)

    def remind(intent, c):
        if "when" not in intent.slots:
            return ActionResult(say="幾時呀？", followup=True, ask="when")
        return ActionResult(say=f"好，{intent.slots['when']}提你")

    r.registry.register("test.remind", remind)
    turn, spoken, resp = run(r, "提我")
    assert spoken == ["幾時呀？"] and ctx.state["pending"]["slot"] == "when"
    turn, spoken, resp = run(r, "後日")
    assert spoken[0].startswith("好，20") and turn.info["tier"] == "followup"


def test_llm_intent_and_candidate_case(tmp_path):
    r, ctx = make(tmp_path, llm=FakeLLM(Intent("volume.set", {"percent": 30}, 0.8, "llm", None, "raw")))
    turn, spoken, resp = run(r, "聲音調去三成")
    assert "百分之三十" in spoken[0] and turn.info["tier"] == "llm" and ctx.speaker.volume == 0.8
    assert turn.info["candidate_case"]["intent"] == "volume.set" and turn.info["llm_raw"] == "raw"
    assert "rules_miss_llm_hit" in turn.info["route_flags"]
    assert approve(r)[1] == ["音量30%。"] and ctx.speaker.volume == 0.3


def test_chat_streams_sentences_to_brain(tmp_path):
    brain = FakeBrain()
    r, ctx = make(tmp_path, brain=brain)
    turn, spoken, resp = run(r, "你係邊個呀你")
    assert spoken == ["你好，我係貓人。", "有乜可以幫你"] and resp.followup and resp.ok
    assert brain.calls == [("你係邊個呀你", "voice")] and turn.info["reply_source"] == "brain"
    assert turn.info["t_brain_first"] == 50.0 and ctx.state["last_reply"] == "你好，我係貓人。有乜可以幫你"
    r.cancel()
    assert brain.cancelled == 1


def test_chat_without_brain_and_brain_error(tmp_path):
    r, ctx = make(tmp_path)
    turn, spoken, resp = run(r, "你鍾意食乜")
    assert spoken == [NO_BRAIN_PHRASE] and not resp.ok and turn.info["reply_source"] == "brain_missing"
    r, ctx = make(tmp_path, brain=FakeBrain(error=RuntimeError("boom")))
    turn, spoken, resp = run(r, "你鍾意食乜")
    assert (
        spoken == [BRAIN_ERROR_PHRASE] and turn.info["reply_source"] == "brain_error" and resp.error == "boom"
    )


def test_llm_chat_reply_spoken_directly_only_when_configured(tmp_path):
    llm = FakeLLM(Intent(CHAT, {"reply": "我係貓人"}, 0.8, "llm"))
    brain = FakeBrain()
    r, ctx = make(tmp_path, llm=llm, brain=brain, answer_chat=True)
    turn, spoken, resp = run(r, "你叫咩名")
    assert spoken == ["我係貓人"] and turn.info["reply_source"] == "llm" and brain.calls == []
    r, ctx = make(tmp_path, llm=llm, brain=brain, answer_chat=False)
    turn, spoken, resp = run(r, "你叫咩名")
    assert brain.calls and turn.info["reply_source"] == "brain"


def test_delegate_posts_to_catman(tmp_path):
    llm = FakeLLM(Intent(DELEGATE, {"task": "睇下路由器"}, 0.8, "llm"))
    catman = FakeCatman()
    r, ctx = make(tmp_path, llm=llm, catman=catman)
    turn, spoken, resp = run(r, "幫我睇下路由器")
    assert resp.followup and "睇下路由器" in spoken[0] and not catman.posted
    turn, spoken, resp = approve(r)
    assert (
        catman.posted == ["睇下路由器"] and spoken == [DELEGATED_PHRASE] and turn.info["action"] == "delegate"
    )
    r, ctx = make(tmp_path, llm=llm, catman=None)
    turn, spoken, resp = run(r, "幫我睇下路由器")
    assert spoken == [NO_CATMAN_PHRASE] and not resp.ok
    r, ctx = make(tmp_path, llm=llm, catman=FakeCatman(fail=True))
    turn, spoken, resp = run(r, "幫我睇下路由器")
    turn, spoken, resp = approve(r)
    assert spoken == [NO_CATMAN_PHRASE] and "down" in resp.error


def test_deliver_alarm_and_shadow_amend(tmp_path):
    r, ctx = make(tmp_path)
    turn = Turn(id="a1", gen=2, kind="alarm")
    turn.payload = ctx.timers.add(0.0, 600, "十分鐘")
    spoken = []
    resp = r.deliver(turn, lambda s: spoken.append(s) or True)
    assert spoken == ["十分鐘到喇"] and resp.followup and turn.info["intent"] == "alarm"
    r.journal.write({"turn_id": "t9", "flags": []})
    r._on_shadow("而家幾點", Intent("time.now"), Intent("date.today", tier="llm"), "t9")
    rec = r.journal.get("t9")
    assert rec["shadow"] == {"intent": "date.today", "slots": {}, "agree": False} and rec["flags"] == [
        "rules_llm_disagree"
    ]


def test_cancelled_turn_does_nothing_more(tmp_path):
    r, ctx = make(tmp_path, brain=FakeBrain())
    turn = Turn(id="t1", gen=1)
    turn.cancelled.set()
    from catman_io.asr import Transcript

    spoken = []
    r.respond(turn, Transcript("你好"), lambda s: spoken.append(s) or True)
    assert spoken == []


@pytest.mark.parametrize("text", ["唔該幫我較個五分鐘嘅鬧鐘", "聽日會唔會落雨"])
def test_common_commands_route_by_rules(tmp_path, text):
    r, ctx = make(tmp_path)
    turn, spoken, resp = run(r, text)
    assert turn.info["tier"] == "rule" and spoken


@pytest.mark.parametrize("lang", ["zh", "unknown", "en"])
def test_remote_blocks_new_non_cantonese_commands_before_normalization(tmp_path, lang):
    from catman_io.asr import Transcript

    r, ctx = make(tmp_path, llm=FakeLLM(error=AssertionError("unexpected LLM call")))
    r.cfg.asr.backend = "remote"
    turn = Turn(id="t", gen=1)
    spoken = []
    reply = r.respond(turn, Transcript("现在几点？", language=lang), spoken.append)
    assert reply.followup and "廣東話" in spoken[0] and "action" not in turn.info
    r.cfg.asr.remote.require_cantonese = False
    turn = Turn(id="u", gen=2)
    r.respond(turn, Transcript("现在几点？", language=lang), spoken.append)
    assert turn.info["intent"] == "time.now"


@pytest.mark.parametrize(
    "text,followup,allowed", [("五分钟", True, True), ("五分钟", False, False), ("计时五分钟", True, False)]
)
def test_remote_mandarin_only_fills_the_asked_parameter(tmp_path, text, followup, allowed):
    from catman_io.asr import Transcript

    r, ctx = make(tmp_path)
    r.cfg.asr.backend = "remote"
    run(r, "幫我校個鬧鐘")
    turn = Turn(id="t", gen=2, followup=followup)
    r.respond(turn, Transcript(text, language="zh"), lambda s: True)
    assert not ctx.timers.pending() and "pending" not in ctx.state and bool(r.confirmation) == allowed
    if allowed:
        approve(r)
        assert ctx.timers.pending()[0].seconds == 300 and turn.info["tier"] == "followup"
