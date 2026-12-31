"""只从设备的 ASR 结果或本机终端进入。没有动作注册项、模型工具或 HTTP 入口。"""

from __future__ import annotations

import json
import re
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from catman_io.intent.normalize import normalize

from .profiles import SAMPLES, Member, Profiles, _write, valid_name

FAILED = "今次未能處理聲紋，資料冇改過。遲啲再試吖。"
CANCELLED = "取消咗，資料冇改過。"
APPROVE = "請喺一分鐘之內，喺小主機確認。"
PROMPTS = (
    "請用平時嘅語速叫我一次，淨係講喚醒詞就得喇。",
    "收到。今次請講快少少，再叫我一次。",
    "好，最後一次，請講慢少少。",
)
_COMMANDS = {
    "register": r"(?:登記|註冊|錄入|新增)(?:我嘅|我個)?聲紋",
    "record": r"(?:重新錄(?:過|製|入)?|重錄|更新)(?:我嘅|我個)?聲紋",
    "rename": r"(?:更改|修改|改)(?:我嘅)?登記(?:稱呼|名字|名)",
    "delete": r"(?:刪除|移除)(?:我嘅|我個)?(?:登記資料|聲紋(?:資料)?|成員檔案)",
    "who": r"(?:你知唔知|你記唔記得)?我係邊個|你認唔認得我",
}


def command(text: str) -> str | None:
    t = normalize(text)
    for key, pattern in _COMMANDS.items():
        if re.fullmatch(r"(?:唔該)?(?:幫我|同我|我想|我要)?(?:" + pattern + r")[呀啊吖啦喇]*", t):
            return key
    return None


def concerns_profiles(text: str) -> bool:
    """额外拦截明确要求委派的档案操作。实际写权限只在本机。"""
    return bool(
        re.search(
            r"聲紋|成員檔案|登記(?:稱呼|名字|資料)|voiceprint|catmaniomember|speakerid",
            normalize(text),
        )
    )


@dataclass(frozen=True)
class Step:
    text: str
    next: str = ""  # name / confirm / sample / approval，空串结束管理流程


class MemberSkill:
    def __init__(self, operation: str, owner: Member | None):
        self.operation = operation
        self.previous = None if operation == "register" else owner
        self.name = self.previous.name if self.previous else ""
        self.stage = ""
        self.samples: list[np.ndarray] = []
        self.retries = 0

    def hear(self, text: str) -> Step:
        if not self.stage:
            if self.operation == "who":
                return Step(f"今次係{self.name}叫我嘅。" if self.previous else "今次我認唔出邊位叫我。")
            if self.operation != "register" and not self.previous:
                return Step("今次我認唔出邊位叫我。請喺小主機管理成員資料。")
            if self.operation in ("register", "rename"):
                self.stage = "name"
                return Step("你想我點稱呼你呀？", self.stage)
            self.stage = "confirm"
            if self.operation == "delete":
                return Step(f"要刪除{self.name}嘅聲紋、聊天記錄同記憶，確認嗎？", self.stage)
            return Step(f"要重新錄過{self.name}嘅聲紋，確認嗎？", self.stage)
        t = normalize(text, strip_wake=False)
        if not t or t in ("取消", "唔使", "算喇", "唔好", "停止"):
            return Step(CANCELLED)
        if self.stage == "name":
            name = re.sub(r"^(?:我叫|叫我|我個名係|我嘅名係)", "", t)
            if not valid_name(name) or name in ("確認", "確定", "好呀", "小貓人"):
                return Step("稱呼未聽清楚，取消咗。")
            self.name = name
            self.stage = "confirm"
            if self.previous:
                return Step(f"將{self.previous.name}嘅登記稱呼改做{name}，確認嗎？", self.stage)
            return Step(f"用{name}呢個稱呼登記聲紋，確認嗎？", self.stage)
        if self.stage != "confirm" or t not in ("確認", "確定", "確認呀", "確定呀"):
            return Step(CANCELLED)
        if self.operation in ("register", "record"):
            self.stage = "sample"
            return Step(PROMPTS[0], self.stage)
        self.stage = "approval"
        return Step(APPROVE, self.stage)

    def sample(self, profiles: Profiles, vector: np.ndarray | None) -> Step:
        if self.stage != "sample" or vector is None:
            return Step(FAILED)
        if not profiles.consistent(self.samples, vector):
            self.retries += 1
            if self.retries > 2:
                return Step("幾次聲音唔一致，取消咗。")
            return Step("今次嘅聲音唔太似，請你再叫我一次。", self.stage)
        self.samples.append(vector)
        if len(self.samples) < SAMPLES:
            return Step(PROMPTS[len(self.samples)], self.stage)
        self.stage = "approval"
        return Step(APPROVE, self.stage)

    def description(self) -> str:
        if self.operation == "register":
            return f"登记新成员「{self.name}」的声纹"
        assert self.previous
        target = f"「{self.previous.name}」({self.previous.key[:8]})"
        if self.operation == "rename":
            return f"将 {target} 改名为「{self.name}」"
        if self.operation == "record":
            return f"替换 {target} 的声纹"
        return f"删除 {target} 的声纹、聊天历史和记忆"

    def apply(self, profiles: Profiles) -> str:
        if self.operation == "delete" and self.previous:
            profiles.delete(self.previous)
            return "已經刪除登記資料、聊天記錄同記憶。"
        if self.operation not in ("register", "rename", "record"):
            raise ValueError("invalid member operation")
        profiles.save(self.name, self.samples if self.operation != "rename" else None, previous=self.previous)
        return "改好稱呼喇。" if self.operation == "rename" else "已經登記好聲紋喇。"


class Approval:
    """本机一次性确认。临时文件只有操作说明和随机编号，向量仅保留在原进程内。"""

    def __init__(self, profiles: Profiles):
        self.profiles = profiles
        self.path = profiles.root / ".approval.json"

    def _read(self) -> dict:
        try:
            data = json.loads(self.path.read_bytes())
        except FileNotFoundError:
            return {}
        return data if data["expires"] > time.time() else {}

    def wait(self, description: str, cancelled: threading.Event, seconds: float = 60) -> bool:
        request = dict(id=secrets.token_hex(16), description=description, expires=time.time() + seconds)
        deadline = time.monotonic() + seconds
        with self.profiles.lock(exclusive=True):
            if self._read():
                return False
            _write(self.path, request)
        try:
            while time.monotonic() < deadline and not cancelled.wait(0.2):
                current = self._read()
                if current.get("id") != request["id"]:
                    break
                if "approved" in current:
                    return current["approved"] is True
            return False
        finally:
            with self.profiles.lock(exclusive=True):
                if not (current := self._read()) or current["id"] == request["id"]:
                    self.path.unlink(missing_ok=True)

    def confirm(self, ask: Callable[[str], bool]) -> bool:
        with self.profiles.lock():
            request = self._read()
        if not request or "approved" in request:
            raise ValueError("no pending member request")
        answer = ask(request["description"])
        with self.profiles.lock(exclusive=True):
            if self._read() != request:
                raise ValueError("member request expired")
            _write(self.path, {**request, "approved": answer})
        return answer
