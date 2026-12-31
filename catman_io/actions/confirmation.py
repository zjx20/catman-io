"""语音操作的二次确认。提问与执行分开，答复只对紧接着的一次免唤醒跟进有效。"""

from __future__ import annotations

import re
import threading
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from catman_io.intent import Intent
from catman_io.intent.normalize import normalize, to_hk
from catman_io.intent.slots import single_answer

from .builtin import duration_label, num_cn, volume_percent

if TYPE_CHECKING:
    from catman_io.dialog import Turn
    from catman_io.intent.rules import RuleSet

    from . import ActionContext

DECLINED = "好，唔做喇。"
NOT_CONFIRMED = "未確認，我冇執行。請再講一次完整嘅要求吖。"
NO_REQUEST = "而家冇等緊確認嘅操作。"

# 必须是完整答句。「好，但係唔好做」「確認點講」和含糊的「嗯」都不能放行。
_YES = re.compile(
    r"(?:(?:我|好[呀啊吖啦]?)?確認|確定|好(?:嘅|的)?|係|系|啱|冇錯|無錯|沒錯|可以|同意|yes|ok|okay)"
    r"[呀啊吖啦喇嘞]*"
)
_NO = re.compile(
    r"(?:唔好|唔使|唔駛|唔要|唔係|唔系|唔啱|唔確認|唔得|唔需要|取消|算|停|"
    r"不要|不用|不確認|不對|不是|no|cancel)(?:做|執行|計時|了)?[呀啊吖啦喇嘞]*"
)


def _http_value(value: object) -> str:
    if isinstance(value, dict) and "hour" in value:
        return f"{value['hour']}點{value.get('minute', 0)}分"
    return str(value)


def confirmation_prompt(intent: Intent, rules: RuleSet, ctx: ActionContext) -> str | None:
    """按最终动作分类，现场规则改名也一样。缺参和无效参数仍交给原动作追问或报错。"""
    if intent.name == "delegate":
        return f"要將「{intent.slots['task']}」交畀後台助手處理，確認嗎？"
    spec = rules.intents.get(intent.name)
    if spec is None or spec.missing(intent.slots):
        return None
    action = spec.action
    if action == "builtin.timer":
        seconds = intent.slots.get("duration")
        if seconds is not None and 0 < int(seconds) <= 86400:
            return f"要幫你計{duration_label(int(seconds))}，確認開始嗎？"
    elif action == "builtin.timer_cancel":
        timers = ctx.timers.pending()
        if len(timers) == 1:
            return f"要取消{duration_label(timers[0].seconds)}嘅計時，確認嗎？"
        if timers:
            return f"要取消晒全部{len(timers)}個計時器，確認嗎？"
    elif action == "builtin.volume_set" and ctx.speaker is not None:
        if intent.slots.get("percent") is not None:
            percent = volume_percent(intent.slots["percent"])
            spoken = "一百" if percent == 100 else num_cn(percent)
            return f"要將音量調到百分之{spoken}，確認嗎？"
    elif isinstance(action, dict) and action.get("type") == "http":
        if str(action.get("method", "GET")).upper() not in ("GET", "HEAD") or action.get("confirm"):
            # 只读出技能和用户提供的参数，不展开请求模板、URL、请求头或环境变量。
            values = "、".join(_http_value(v) for v in intent.slots.values())
            detail = f"，參數係{values}" if values else ""
            return f"要執行「{spec.description or spec.name}」{detail}，確認嗎？"
    return None


@dataclass(frozen=True)
class PendingAction:
    """只保存参数快照和回合标识，不留音频，不从历史恢复。"""

    intent: Intent
    prompt: str
    rules: RuleSet
    gen: int
    cancelled: threading.Event
    expires: float
    cancel_ids: tuple[int, ...] | None

    @classmethod
    def bind(
        cls, turn: Turn, intent: Intent, prompt: str, rules: RuleSet, ctx: ActionContext
    ) -> PendingAction | None:
        window = ctx.cfg.dialog.followup_question_seconds
        if turn.forced_end or window <= 0 or len(prompt) > 300:
            return None
        spec = rules.intents.get(intent.name)
        cancel_ids = None
        if spec and spec.action == "builtin.timer_cancel":
            cancel_ids = tuple(t.id for t in ctx.timers.pending())
        # 正常窗口由 Dialog 从播完开始计。另设上限，避免陈旧任务在异常延迟后提交。
        expires = ctx.clock() + max(30, window)
        return cls(deepcopy(intent), prompt, rules, turn.gen, turn.cancelled, expires, cancel_ids)

    def valid(self, turn: Turn, rules: RuleSet, ctx: ActionContext) -> bool:
        return (
            turn.kind == "voice"
            and turn.gen == self.gen + 1
            and turn.followup
            and turn.t_wake is None
            and not turn.barge_in
            and not turn.reprompted
            and not turn.forced_end
            and not turn.cancelled.is_set()
            and not self.cancelled.is_set()
            and rules is self.rules
            and ctx.clock() <= self.expires
            and (self.cancel_ids is None or self.cancel_ids == tuple(t.id for t in ctx.timers.pending()))
        )

    def decision(self, text: str) -> bool | None:
        text = normalize(text, strip_wake=False)
        if _NO.fullmatch(text):
            return False
        if _YES.fullmatch(text):
            return True
        spec = self.rules.intents.get(self.intent.name)
        if spec and spec.action == "builtin.timer" and text == "確認開始":
            return True
        if self.cancel_ids and text == "確認取消":
            return True
        return None

    def correction(self, text: str) -> Intent | None:
        """改口只能生成新的问题，绝不把新数值当作确认。"""
        spec = self.rules.intents.get(self.intent.name)
        if spec is None:
            return None
        if spec.action == "builtin.timer":
            slot = "duration"
        elif spec.action == "builtin.volume_set":
            slot = "percent"
        else:
            return None
        text = re.sub(
            r"^(?:唔[係系]|不是|唔啱|不對)?[,、。\s]*(?:改[做造成為返]|[係系是]|應該[係系是])?",
            "",
            to_hk(text).strip(),
        )
        value = single_answer(self.rules.types[slot], text)
        if value is None:
            return None
        return replace(self.intent, slots={**self.intent.slots, slot: value}, raw=text)
