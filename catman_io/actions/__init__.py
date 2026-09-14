"""动作层：意图 → 做事 → 一句要念的话。

内置动作（``builtin.py``）覆盖報時 / 計時 / 音量 / 停 / 天氣 等；通用 ``http`` 动作（``http.py``）
让新技能只改 YAML 就能加。动作拿到的是 :class:`ActionContext`（时钟、扬声器、定时器、大脑、catman…），
返回 :class:`ActionResult`。

必填槽位（规则 ``slots`` 里不带 ``?`` 的）缺了，:class:`ActionRegistry` 不执行动作，先按规则的 ``ask`` 追问；
所以动作拿到的意图必填槽位都在。动作自己也可以返回 ``ask``（要不要问取决于运行时状态的情况）。
"""

from __future__ import annotations

import datetime as dt
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from catman_io.intent import Intent

if TYPE_CHECKING:
    from catman_io.brain import Brain
    from catman_io.brain.catman import CatmanClient
    from catman_io.config import Config
    from catman_io.intent.rules import IntentSpec
    from catman_io.tts.speaker import Speaker

    from .timers import TimerService

log = logging.getLogger(__name__)


@dataclass
class ActionResult:
    say: str | None = None  # 要念的话；None = 不出声
    followup: bool = False  # 期待用户接着说（更长的跟进窗口）
    # 追问的槽位名（例如 "duration"）：缺了它做不了事，say 是反问。用户接着说的话先按这个槽位解析（其它还缺的
    # 槽位也顺带解析），有收获就带着再执行本意图（责任在 responder），什么都没解析到才当一句新话路由
    ask: str | None = None
    ok: bool = True
    error: str | None = None
    data: dict[str, Any] = field(default_factory=dict)  # 写进日志


HttpFn = Callable[[str, str, dict[str, str], bytes | None, float], tuple[int, bytes]]


@dataclass
class ActionContext:
    cfg: Config
    timers: TimerService
    speaker: Speaker | None = None
    brain: Brain | None = None
    catman: CatmanClient | None = None
    http: HttpFn | None = None
    now: Callable[[], dt.datetime] = dt.datetime.now
    clock: Callable[[], float] = time.monotonic
    state: dict[str, Any] = field(default_factory=dict)  # last_reply 之类跨回合的小状态


ActionFn = Callable[[Intent, ActionContext], ActionResult]


class ActionRegistry:
    def __init__(self) -> None:
        self._fns: dict[str, ActionFn] = {}

    def register(self, name: str, fn: ActionFn) -> None:
        self._fns[name] = fn

    def names(self) -> list[str]:
        return sorted(self._fns)

    def run(self, intent: Intent, spec: IntentSpec | None, ctx: ActionContext) -> ActionResult:
        action = spec.action if spec is not None else None
        say_template = spec.say if spec is not None else None
        if action is None:
            return ActionResult(ok=False, error=f"intent {intent.name} has no action")
        slot = spec.missing(intent.slots) if spec is not None else None
        if slot is not None:
            return ActionResult(say=spec.ask_for(slot), followup=True, ask=slot)
        if isinstance(action, str):
            fn = self._fns.get(action)
            if fn is None:
                return ActionResult(ok=False, error=f"unknown action {action!r}")
            result = fn(intent, ctx)
        elif isinstance(action, dict) and action.get("type") == "http":
            from .http import http_action

            result = http_action(action, intent, ctx)
        else:
            return ActionResult(ok=False, error=f"bad action spec for {intent.name}: {action!r}")
        # say 模板描述的是"做完了"：追问（ask）时动作还没做，那句反问必须原样念出，
        # 否则用户听到的是一句不成立的完成语，而 responder 仍在等这个槽位
        if say_template and result.ok and not result.ask:
            from .http import render

            result.say = render(say_template, {**intent.slots, "text": intent.raw or "", "r": result.data})
        if spec is not None and spec.followup:
            result.followup = True
        return result


def default_registry() -> ActionRegistry:
    from . import builtin

    reg = ActionRegistry()
    builtin.register_all(reg)
    return reg


__all__ = ["ActionContext", "ActionFn", "ActionRegistry", "ActionResult", "default_registry"]
