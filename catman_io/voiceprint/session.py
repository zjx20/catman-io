"""一次唤醒只有一个归属对象，由这次唤醒下的所有回合共享。"""

from __future__ import annotations

import time
from concurrent.futures import Future
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from catman_io.config import Config
    from catman_io.stream.memory import LiveMemory

    from .profiles import Member
    from .remote import Match
    from .skill import MemberSkill


class WakeSession:
    def __init__(self, pending: Future[Match] | None = None):
        self._pending = pending
        self.member: Member | None = None
        self._memory: LiveMemory | None = None
        self.management: MemberSkill | None = None

    def memory(self, cfg: Config) -> LiveMemory:
        """只在归属确定后由 worker 打开，迟到的日志也使用原会话的文件。"""
        from catman_io.stream.memory import LiveMemory

        if self._memory is None:
            self._memory = LiveMemory(cfg, self.member)
        return self._memory

    def resolve(self, cutoff: float | None = None) -> Member | None:
        """只取一次现成结果。即使 worker 很晚才处理预览，也以预览实际到达时刻为准。"""
        pending, self._pending = self._pending, None
        if pending is not None and pending.done() and not pending.cancelled():
            cutoff = time.monotonic() if cutoff is None else cutoff
            if pending.exception() is None:
                result = pending.result()
                if result.ready_at <= cutoff:
                    self.member = result.member
        return self.member

    def end(self) -> None:
        """丢弃未采用的结果和未完成的登记。已完成回合仍按已确定的归属记账。"""
        self._pending = None
        self.management = None
