"""应答器：听清一句话之后——路由意图 → 执行动作 / 问大脑 / 交给 catman → 按句念出来，
并把过程记进 turn.info（日志用）。

动作层会追问缺的槽位（``ActionResult.ask``，例如「要計幾耐呀？」）：责任在这里记住"等一个 duration"，
下一句话先交给 ``RuleSet.fill``——按被问的槽位解析（「三十分鐘」「十個字」），其它还缺的槽位也顺带解析
（「邊日呀？」→「聽日七點半」两个都填上）——有收获就带着已攒的槽位再执行同一个意图，还缺就会再问下一个；
什么都没解析到（用户改口问别的）就当普通一句话路由。追问只保留 ``PENDING_SLOT_SECONDS``，且只给一次机会。
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from typing import Any

from catman_io.actions import ActionContext, ActionRegistry
from catman_io.actions.confirmation import (
    DECLINED,
    NO_REQUEST,
    NOT_CONFIRMED,
    PendingAction,
    confirmation_prompt,
)
from catman_io.asr import Transcript
from catman_io.brain import Brain
from catman_io.brain.catman import CatmanClient, CatmanError
from catman_io.config import Config
from catman_io.dialog import Turn
from catman_io.intent import Intent
from catman_io.intent.llm import CHAT, DELEGATE
from catman_io.intent.normalize import normalize
from catman_io.intent.router import IntentRouter
from catman_io.intent.slots import single_answer
from catman_io.journal import Journal
from catman_io.pipeline import LiveHandoff, Response
from catman_io.tts import SENTENCE_END

log = logging.getLogger(__name__)

NO_BRAIN_PHRASE = "我淨係識做啲簡單嘢，呢個我答唔到。"
BRAIN_ERROR_PHRASE = "大腦連唔到，等陣再試。"
DELEGATED_PHRASE = "好，交咗俾 catman，搞掂會喺微信話你知。"
NO_CATMAN_PHRASE = "而家未接到 catman，做唔到呢件事。"
# 追问一个槽位后等答案等多久：跟进窗口本身是 followup_question_seconds（默认 10 s），
# 再留一点给"重新叫唤醒词再答"的情况
PENDING_SLOT_SECONDS = 30.0


class IntentResponder:
    def __init__(
        self,
        cfg: Config,
        router: IntentRouter,
        registry: ActionRegistry,
        ctx: ActionContext,
        *,
        brain: Brain | None = None,
        catman: CatmanClient | None = None,
        journal: Journal | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.cfg = cfg
        self.router = router
        self.registry = registry
        self.ctx = ctx
        self.brain = brain
        self.catman = catman
        self.journal = journal
        self.clock = clock
        self.confirmation: PendingAction | None = None
        router.on_shadow = self._on_shadow

    # ---- Responder 接口 ----

    def respond(
        self, turn: Turn, transcript: Transcript, speak: Callable[[str], bool]
    ) -> Response | LiveHandoff:
        info = turn.info
        hybrid = self.cfg.hybrid_enabled
        proposal, self.confirmation = self.confirmation, None
        if hybrid and self.cfg.live.mode == "tutor":
            return LiveHandoff("tutor")
        restricted = (
            self.cfg.asr.backend == "remote"
            and (hybrid or self.cfg.asr.remote.require_cantonese)
            and transcript.language != "yue"
        )
        pending = self.ctx.state.pop("pending", None)  # 只给一次机会：答非所问就作废
        allow_fill = not restricted or (turn.followup and transcript.language == "zh")
        if proposal is not None:
            self.router.store.reload_if_changed()
            answer = self._answer_confirmation(turn, transcript, speak, proposal, allow_fill)
            if answer is not None:
                return answer
        elif normalize(transcript.text, strip_wake=False) in ("確認", "確定"):
            info.update(
                confirmation="invalid", tier="rule", intent="confirmation", t_intent_done=self.clock()
            )
            return self._finish(turn, speak, NO_REQUEST, "rule", remember=False)
        if pending is not None and allow_fill and self.clock() <= pending["expires"]:
            filled = self._fill_pending(pending, transcript.text, single=restricted)
            if filled is not None:
                info["t_intent_done"] = self.clock()
                info["text_normalized"] = normalize(transcript.text)
                info["tier"] = "followup"
                info["route_flags"] = ["slot_filled"]
                info["intent"] = filled.name
                info["rule_id"] = filled.rule_id
                info["slots"] = filled.slots
                info["confidence"] = filled.confidence
                log.info(
                    "turn %s fills %s %s from %r (asked %s)",
                    turn.id,
                    filled.name,
                    sorted(set(filled.slots) - set(pending["slots"])),
                    transcript.text,
                    pending["slot"],
                )
                if turn.cancelled.is_set():
                    return Response(info={})
                return self._act(turn, filled, speak)
        if restricted:
            # 归一化会把「現在」改成「而家」，须在规则和文字 LLM 之前判断语种。
            if hybrid:
                return LiveHandoff("non_cantonese")
            info["tier"] = "language"
            info["t_intent_done"] = self.clock()
            return self._finish(
                turn, speak, "可唔可以用廣東話再講一次呀？", "language", followup=True, remember=False
            )
        route = self.router.route(transcript.text, shadow_tag=turn.id)
        if hybrid and (route.intent is None or route.intent.name == CHAT):
            return LiveHandoff("rule_miss")
        info["t_intent_done"] = self.clock()
        info["text_normalized"] = route.normalized
        info["tier"] = route.tier
        info["route_flags"] = route.flags
        info["intent_ms"] = round((route.elapsed_rule + route.elapsed_llm) * 1000, 1)
        if route.error:
            info["route_error"] = route.error
        intent = route.intent
        if intent is not None:
            info["intent"] = intent.name
            info["rule_id"] = intent.rule_id
            info["slots"] = intent.slots
            info["confidence"] = intent.confidence
            if intent.tier == "llm":
                info["llm_raw"] = intent.raw
                if intent.name not in (CHAT, DELEGATE):
                    info["candidate_case"] = {
                        "text": transcript.text,
                        "intent": intent.name,
                        "slots": intent.slots,
                        "source": "llm",
                        "turn_id": turn.id,
                    }
        log.info(
            "turn %s intent: %s (%s) %s", turn.id, intent.name if intent else None, route.tier, route.flags
        )
        if turn.cancelled.is_set():
            return Response(info={})
        if intent is None or intent.name == CHAT:
            reply = (intent.slots.get("reply") if intent else None) or ""
            if reply and self.cfg.intent.llm.answer_chat:
                return self._finish(turn, speak, reply, "llm")
            return self._chat(turn, transcript.text, speak)
        return self._act(turn, intent, speak)

    def deliver(self, turn: Turn, speak: Callable[[str], bool]) -> Response:
        self.confirmation = None
        payload = turn.payload
        say = (
            getattr(payload, "say", None)
            or (payload.get("say") if isinstance(payload, dict) else None)
            or "時間到喇"
        )
        turn.info["intent"] = "alarm"
        turn.info["tier"] = "timer"
        return self._finish(turn, speak, str(say), "timer", followup=True)

    def cancel(self) -> None:
        self.confirmation = None
        if self.brain is not None:
            self.brain.cancel()

    # ---- 各条路 ----

    def _answer_confirmation(
        self,
        turn: Turn,
        transcript: Transcript,
        speak: Callable[[str], bool],
        proposal: PendingAction,
        allow_fill: bool,
    ) -> Response | None:
        answer = proposal.decision(transcript.text)
        valid = proposal.valid(turn, self.router.rules, self.ctx)
        if answer is None:
            # 换话题走普通路由。只答新时长或百分比时，再读一遍新值等确认。
            if not valid or not allow_fill:
                return None
            intent = proposal.correction(transcript.text)
            if intent is None:
                if transcript.language == "yue" and (hit := self.router.rules.match(transcript.text)):
                    if hit.name == "repeat":
                        turn.info.update(intent="repeat", tier="followup", t_intent_done=self.clock())
                        return self._ask_confirmation(turn, speak, proposal.intent, proposal.prompt)
                return None
        else:
            if turn.cancelled.is_set():
                return Response()
            # 实测 SenseVoice 会把「確認」这两个字标为 en。仅对明确的中文确认词放宽语种，
            # 「好」「係」等更短的答句仍要有中粤语判定。拒绝操作不依赖语种。
            explicit = normalize(transcript.text, strip_wake=False) in (
                "確認",
                "我確認",
                "確定",
                "確認開始",
                "確認取消",
            )
            if not valid or (answer and transcript.language not in ("zh", "yue") and not explicit):
                turn.info.update(confirmation="invalid", tier="followup", intent="confirmation")
                return self._finish(turn, speak, NOT_CONFIRMED, "rule", remember=False)
            intent = proposal.intent
        info = turn.info
        info.update(
            tier="followup",
            intent=intent.name,
            slots=intent.slots,
            text_normalized=normalize(transcript.text),
            t_intent_done=self.clock(),
        )
        if answer is False:
            info["confirmation"] = "declined"
            return self._finish(turn, speak, DECLINED, "followup", remember=False)
        if answer is True:
            info["confirmation"] = "confirmed"
        return self._act(turn, intent, speak, approved=proposal if answer is True else None)

    def _ask_confirmation(
        self, turn: Turn, speak: Callable[[str], bool], intent: Intent, prompt: str
    ) -> Response:
        proposal = PendingAction.bind(turn, intent, prompt, self.router.rules, self.ctx)
        if proposal is None:
            turn.info["confirmation"] = "invalid"
            return self._finish(turn, speak, NOT_CONFIRMED, "rule", remember=False)
        turn.info.update(confirmation="pending", reply_source="rule")
        spoken = speak(prompt)
        if spoken is False or turn.cancelled.is_set() or turn.info.get("tts_failed"):
            turn.info["confirmation"] = "invalid"
            return Response(ok=False, error="confirmation prompt not delivered")
        self.confirmation = proposal
        return Response(followup=True)

    def _act(
        self,
        turn: Turn,
        intent: Intent,
        speak: Callable[[str], bool],
        *,
        approved: PendingAction | None = None,
    ) -> Response:
        rules = approved.rules if approved else self.router.rules
        info = turn.info
        if turn.cancelled.is_set():
            return Response()
        if not approved and (intent.name != DELEGATE or self.catman is not None):
            prompt = confirmation_prompt(intent, rules, self.ctx)
            if prompt:
                return self._ask_confirmation(turn, speak, intent, prompt)
        if intent.name == DELEGATE:
            return self._delegate(turn, intent, speak)
        spec = rules.intents.get(intent.name)
        info["action"] = (
            spec.action
            if spec and isinstance(spec.action, str)
            else (f"http:{intent.name}" if spec else None)
        )
        result = self.registry.run(intent, spec, self.ctx)
        info["t_action_done"] = self.clock()
        info["action_ok"] = result.ok
        if result.ask:
            info["ask"] = result.ask
            self.ctx.state["pending"] = {
                "intent": intent.name,
                "slots": dict(intent.slots),
                "slot": result.ask,
                "rule_id": intent.rule_id,
                "expires": self.clock() + PENDING_SLOT_SECONDS,
            }
        if result.error:
            info["action_error"] = result.error
        if result.data:
            info["action_data"] = _jsonable(result.data)
        if intent.name in ("repeat", "stop"):
            return self._finish(
                turn, speak, result.say, "rule", followup=result.followup, remember=False, ok=result.ok
            )
        return self._finish(
            turn, speak, result.say, intent.tier, followup=result.followup, ok=result.ok, error=result.error
        )

    def _fill_pending(self, pending: dict[str, Any], text: str, *, single: bool = False) -> Intent | None:
        """上一回合追问了某个槽位：在这句话里找它，其它还缺的槽位也顺带找；一个都没找到就不算回答。"""
        rules = self.router.rules
        spec = rules.intents.get(pending["intent"])
        if spec is None:
            return None
        t = normalize(text)
        asked = pending["slot"]
        if single:
            # 普通话仅接受整个回答就是被问的结构化参数，避免在新命令中截取数字。
            st = rules.types.get(spec.slot_type(asked))
            if st is None:
                return None
            value = single_answer(st, text)
            if value is None:
                return None
            found = {asked: value}
        else:
            found = rules.fill(spec, t, asked=asked, have=pending["slots"], normalized=True)
        if not found:
            return None
        slots = {**pending["slots"], **found}
        return Intent(pending["intent"], slots, 1.0, "followup", pending["rule_id"], t)

    def _delegate(self, turn: Turn, intent: Intent, speak: Callable[[str], bool]) -> Response:
        task = str(intent.slots.get("task") or "").strip()
        if self.cfg.voiceprint.enabled:
            from catman_io.voiceprint.skill import concerns_profiles

            if concerns_profiles(task):
                return self._finish(turn, speak, "成員資料只可以喺本機管理。", "rule", remember=False)
        turn.info["delegated_task"] = task
        if self.catman is None:
            turn.info["action_ok"] = False
            return self._finish(
                turn, speak, NO_CATMAN_PHRASE, "delegate", ok=False, error="catman not configured"
            )
        try:
            self.catman.post(task)
        except CatmanError as e:
            log.warning("delegate failed: %s", e)
            turn.info["action_ok"] = False
            return self._finish(turn, speak, NO_CATMAN_PHRASE, "delegate", ok=False, error=str(e))
        turn.info["action"] = "delegate"
        turn.info["action_ok"] = True
        turn.info["t_action_done"] = self.clock()
        return self._finish(turn, speak, DELEGATED_PHRASE, "delegate")

    def _chat(self, turn: Turn, text: str, speak: Callable[[str], bool]) -> Response:
        if self.brain is None:
            return self._finish(
                turn, speak, NO_BRAIN_PHRASE, "brain_missing", ok=False, error="no brain configured"
            )
        spoken: list[str] = []
        try:
            for sentence in _sentences(self.brain.chat(text, session="voice"), turn):
                if "t_brain_first" not in turn.info:
                    turn.info["t_brain_first"] = self.clock()
                if turn.cancelled.is_set():
                    break
                speak(sentence)
                spoken.append(sentence)
        except Exception as e:  # noqa: BLE001
            log.warning("brain failed: %s", e)
            if not spoken and not turn.cancelled.is_set():
                return self._finish(turn, speak, BRAIN_ERROR_PHRASE, "brain_error", ok=False, error=str(e))
            turn.info["error"] = str(e)
        reply = "".join(spoken)
        turn.info["reply_source"] = "brain"
        if reply:
            self.ctx.state["last_reply"] = reply
        return Response(ok=True, followup=True)

    def _finish(
        self,
        turn: Turn,
        speak: Callable[[str], bool],
        say: str | None,
        source: str,
        *,
        followup: bool = False,
        remember: bool = True,
        ok: bool = True,
        error: str | None = None,
    ) -> Response:
        turn.info["reply_source"] = source
        if say:
            speak(say)
            if remember:
                self.ctx.state["last_reply"] = say
        return Response(ok=ok, error=error, followup=followup)

    def _on_shadow(self, text: str, rule_intent: Intent, llm_intent: Intent | None, tag: Any) -> None:
        agree = llm_intent is not None and llm_intent.name == rule_intent.name
        shadow = {
            "intent": llm_intent.name if llm_intent else None,
            "slots": llm_intent.slots if llm_intent else None,
            "agree": agree,
        }
        log.info(
            "shadow check for %s: rule=%s llm=%s agree=%s", tag, rule_intent.name, shadow["intent"], agree
        )
        if self.journal is not None and tag:
            self.journal.amend(
                str(tag), patch={"shadow": shadow}, flags_add=[] if agree else ["rules_llm_disagree"]
            )


def _sentences(chunks: Iterator[str], turn: Turn) -> Iterator[str]:
    """把流式文本按句切开：遇到句末标点就吐出一句，剩余的最后吐。"""
    buf = ""
    for chunk in chunks:
        if turn.cancelled.is_set():
            return
        buf += chunk
        while True:
            idx = next((i for i, ch in enumerate(buf) if ch in SENTENCE_END), -1)
            if idx < 0:
                break
            sentence, buf = buf[: idx + 1].strip(), buf[idx + 1 :]
            if sentence:
                yield sentence
    tail = buf.strip()
    if tail:
        yield tail


def _jsonable(d: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in d.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[k] = v
        elif isinstance(v, (list, dict)):
            out[k] = v
        else:
            out[k] = str(v)
    return out


def build_responder(
    cfg: Config, *, speaker=None, journal: Journal | None = None, timers=None, clock=time.monotonic
):
    """按配置组装：规则库 → 路由器（含 LLM 层）→ 动作 → 大脑 / catman。"""
    from catman_io.actions import default_registry
    from catman_io.actions.timers import TimerService
    from catman_io.brain import build_brain
    from catman_io.brain.catman import build_catman
    from catman_io.intent import rule_store
    from catman_io.intent.router import build_router

    # 混合模式只在本机匹配规则，落空时由 Live 直接听原声，不启用文字 LLM 或影子请求。
    use_live = cfg.live.enabled or cfg.hybrid_enabled
    router = IntentRouter(rule_store(cfg)) if use_live else build_router(cfg)
    brain = None if use_live else build_brain(cfg)
    catman = build_catman(cfg)
    timers = timers or TimerService()
    ctx = ActionContext(cfg=cfg, timers=timers, speaker=speaker, brain=brain, catman=catman, clock=clock)
    responder = IntentResponder(
        cfg, router, default_registry(), ctx, brain=brain, catman=catman, journal=journal, clock=clock
    )
    if catman is not None:
        health = catman.probe()
        log.info("catman at %s: %s", cfg.brain.catman.base_url, "reachable" if health else "unreachable")
    log.info(
        "responder: %d intents, llm=%s, brain=%s, catman=%s",
        len(router.rules.intents),
        "on" if router.llm else "off",
        "on" if brain else "off",
        "on" if catman else "off",
    )
    return responder
