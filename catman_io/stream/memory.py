"""Live 的两份跨会话文字数据。历史按轮追加，短期和长期记忆共用一个小文件。"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import re
import secrets
import tempfile
import threading
import unicodedata
from contextlib import contextmanager
from pathlib import Path

import zhconv

from catman_io.config import Config
from catman_io.dialog import Turn
from catman_io.voiceprint.profiles import Member, Profiles

log = logging.getLogger(__name__)
# 一个 webdemo 进程里的多个浏览器会话共享文件，追加和替换要互斥。
_LOCK = threading.Lock()
_LIMIT = 3
_SNIPPET = 120
_NOTE_LIMIT = 32  # 每种记忆独立限制条数，防止大量极短笔记的元数据挤满上下文。
NOTE_CHARS = 240


class MemoryRequestError(ValueError):
    """可安全回传的工具参数或容量错误，消息里不能包含原文。"""


class MemoryFull(MemoryRequestError):
    """长期记忆需要用户决定取舍。"""


def _line(row: dict) -> bytes:
    return (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def _replace(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(out.name)
    try:
        with out:
            out.write(data)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _record(raw: bytes, cutoff: dt.date) -> dict | None:
    """忽略断电留下的半行。只读已知字段，不能把额外的本地数据交给模型。"""
    if len(raw) > 16384:
        return None
    try:
        row = json.loads(raw)
        if not isinstance(row, dict) or not all(
            isinstance(row.get(k), str) and row[k].strip() for k in ("at", "user", "assistant")
        ):
            return None
        stamp = dt.datetime.fromisoformat(row["at"])
        if stamp.date() < cutoff:
            return None
        user, reply = row["user"][:512], row["assistant"][:1024]
        (user + reply).encode()  # 排除 JSON 转义的孤立代理码点
        record = {"at": stamp.isoformat(timespec="seconds"), "user": user, "assistant": reply}
        if row.get("kind") in ("practice", "teach", "command", "memory"):
            record["kind"] = row["kind"]
        return record
    except (ValueError, RecursionError):
        return None


def _plain(text: str) -> str:
    return re.sub(r"[\W_]", "", unicodedata.normalize("NFKC", text).lower())


def keywords(query: str) -> set[str]:
    """空格、逗号等分隔关键词，按字面匹配。保留单字，如「貓」。"""
    parts = re.split(r"[\s,，、;；]+", query)
    return {word for p in parts if (word := _plain(p))}


def _snippet(text: str, terms: set[str]) -> str:
    if len(text) <= _SNIPPET:
        return text
    # 直接截取原文，简繁转换、标点折叠后的位置不一定与原文一致。
    for start in range(0, len(text), _SNIPPET // 2):
        part = text[start : start + _SNIPPET]
        plain = _plain(part)
        if any(t in plain for t in terms):
            return part
    return text[:_SNIPPET]


def _regex(pattern: str):
    """模型提供的模式只交给 RE2。缺依赖、表达式无效时不回退到 Python re。"""
    if not pattern.strip() or len(pattern) > 128:
        raise MemoryRequestError("Use a nonempty pattern of at most 128 characters.")
    try:
        import re2
    except ImportError:
        log.warning("Live regex search requires google-re2 from the live extra")
        raise MemoryRequestError("Regex unavailable. Use keywords.") from None
    opts = re2.Options()
    opts.log_errors = False
    opts.max_mem = 128 * 1024
    opts.never_capture = True
    try:
        expr = re2.compile(pattern, options=opts)
    except (re2.error, UnicodeError):
        raise MemoryRequestError("Invalid or unsupported RE2 pattern. Use keywords.") from None
    if expr.search(""):
        raise MemoryRequestError("Use a pattern that cannot match an empty string.")
    return expr


class LiveMemory:
    def __init__(self, cfg: Config, member: Member | None = None):
        self.profiles = Profiles(cfg) if cfg.voiceprint.enabled else None
        self.member = member
        root = cfg.data_path
        if self.profiles:
            # 访客在所有入口都被拒绝。即使有旧版共享文件，也绝不回退到共享目录。
            root = self.profiles.root / (member.key if member else ".guest")
        self.path = root / "history.jsonl"
        self.notes_path = root / "memories.jsonl"
        self.config = cfg.live.memory
        self._cleaned: dt.date | None = None

    @property
    def enabled(self) -> bool:
        return self.config.enabled and (self.profiles is None or self.member is not None)

    @contextmanager
    def _access(self):
        with _LOCK:
            if not self.profiles:
                yield
                return
            if self.member is None:
                raise OSError("no member")
            with self.profiles.access(self.member):
                if self.path.is_symlink() or self.notes_path.is_symlink():
                    raise OSError("invalid member memory path")
                yield

    def _migrate(self) -> None:
        if self.profiles:
            return
        # 早期版本把聊天历史称作 memory。两份文件同时存在时不覆盖任何一份。
        old = self.path.with_name("memory.jsonl")
        if not self.path.exists() and old.is_file():
            old.rename(self.path)

    def remember(self, turn: Turn, status: str, now: dt.datetime) -> None:
        """到播报结束才追加。查旧记录的答复不作为新的聊天证据再次存入。"""
        info = turn.info
        intent = info.get("intent")
        if (
            not self.enabled
            or info.get("tier") == "member"
            or status != "ok"
            or turn.kind != "voice"
            or turn.cancelled.is_set()
            or turn.forced_end
            or info.get("error")
            or info.get("ok") is False
            or info.get("action_ok") is False
            or info.get("confirmation") in ("declined", "invalid")
            or intent in ("history.search", "unclear")
        ):
            return
        user = (info.get("asr_text") or "").strip()
        reply = (info.get("reply_text") or "").strip()
        if not user or not reply:
            return
        row = {"at": now.isoformat(timespec="seconds"), "user": user[:512], "assistant": reply[:1024]}
        if intent in ("practice", "teach"):
            row["kind"] = intent
        elif intent == "memory.update":
            row["kind"] = "memory"
        elif info.get("action") or info.get("ask") or info.get("confirmation"):
            row["kind"] = "command"
        try:
            data = _line(row)
            with self._access():
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._prune(now.date(), len(data))
                with open(self.path, "ab", opener=lambda path, flags: os.open(path, flags, 0o600)) as f:
                    f.write(data)
        except (OSError, UnicodeError) as exc:
            log.warning("Live history write failed (%s)", type(exc).__name__)
            self._cleaned = None

    def _cutoff(self, today: dt.date) -> dt.date:
        return today - dt.timedelta(days=self.config.keep_days - 1)

    def _prune(self, today: dt.date, extra: int = 0) -> None:
        """首次检索或追加、跨天、写满时清理。写满预留四分之一空间，避免每轮重写 USB。"""
        if self._cleaned is None:
            self._migrate()
        try:
            size = self.path.stat().st_size
        except FileNotFoundError:
            self._cleaned = today
            return
        limit = self.config.max_bytes
        full = size + extra > limit
        if self._cleaned == today and not full:
            return
        budget = min(limit * 3 // 4, limit - extra) if full else limit
        with self.path.open("rb") as f:
            if size > budget:
                f.seek(size - budget - 1)
                f.readline()  # 可能恰好落在一条记录中间
            raw = f.read()
        cutoff = self._cutoff(today)
        kept = b"".join(line + b"\n" for line in raw.splitlines() if _record(line, cutoff))
        if len(kept) != size or kept != raw:
            _replace(self.path, kept)
        self._cleaned = today

    def recent(self, now: dt.datetime, turns: int) -> list[dict]:
        """只读文件尾部，唤醒时不扫描整份聊天历史。已执行的动作和记忆维护不自动带入新会话。"""
        count = min(turns, self.config.recent_turns)
        if not self.enabled or count <= 0:
            return []
        with self._access():
            self._migrate()
            try:
                with self.path.open("rb") as f:
                    size = f.seek(0, os.SEEK_END)
                    limit = min(self.config.max_bytes, 65536)
                    if size > limit:
                        f.seek(size - limit - 1)
                        f.readline()
                    else:
                        f.seek(0)
                    lines = f.read().splitlines()
            except FileNotFoundError:
                return []
        cutoff = self._cutoff(now.date())
        earliest = now - dt.timedelta(hours=self.config.recent_hours)
        rows = []
        for line in reversed(lines):
            row = _record(line, cutoff)
            if not row or row.get("kind") in ("memory", "command"):
                continue
            stamp = dt.datetime.fromisoformat(row["at"])
            if (stamp.tzinfo is None) != (now.tzinfo is None) or not earliest <= stamp <= now:
                continue
            rows.append(row)
            if len(rows) == count:
                break
        return rows[::-1]

    def search(
        self,
        terms: set[str],
        now: dt.datetime,
        *,
        pattern: str | None = None,
        source: str = "both",
        days: int | None = None,
    ) -> list[dict]:
        """关键词按命中数、正则按时间排序。限定说话方时也只返回该方片段。"""
        if not self.enabled or (not terms and pattern is None):
            return []
        if source not in ("both", "user", "assistant"):
            raise MemoryRequestError("Use both, user or assistant.")
        if days is not None and (type(days) is not int or not 1 <= days <= self.config.keep_days):
            raise MemoryRequestError("Use a valid number of days within the retention period.")
        fields = ("user", "assistant") if source == "both" else (source,)
        expr = _regex(pattern) if pattern is not None else None
        with self._access():
            self._prune(now.date())
            try:
                data = self.path.read_bytes()
            except FileNotFoundError:
                return []
        cutoff = now.date() - dt.timedelta(days=(days or self.config.keep_days) - 1)
        if expr is not None:
            matches = []
            # 普通未锚定模式先在原始行上排除无关记录，命中后仍逐字段复核。
            # 边界、转义及 JSON 转义都可能改变匹配位置，这些情况必须先解码。
            prefilter = not any(c in pattern for c in "^$\\")
            for line in reversed(data.splitlines()):
                if prefilter and b"\\" not in line and not expr.search(line):
                    continue
                if not (row := _record(line, cutoff)):
                    continue
                snippet = {}
                for key in fields:
                    if hit := expr.search(row[key]):
                        start = max(0, hit.start() - max(0, _SNIPPET - len(hit[0])) // 2)
                        snippet[key] = row[key][start : start + _SNIPPET]
                if snippet:
                    for key in fields:
                        snippet.setdefault(key, row[key][:_SNIPPET])
                    matches.append({**_metadata(row), **snippet})
                    if len(matches) == _LIMIT:
                        break
            return matches

        # 只转换查询词，避免在小主机上对成千上万条记录逐字做简繁转换。
        forms = [{t, zhconv.convert(t, "zh-cn"), zhconv.convert(t, "zh-hk")} for t in terms]
        variants = set().union(*forms)
        # 先查首尾字，跳过完全无关的行。纯汉字直接查 UTF-8，其他情况要处理全角和大小写。
        han = all("一" <= c <= "鿿" for s in variants for c in (s[0], s[-1]))
        ends = {(s[0].encode(), s[-1].encode()) if han else (s[0], s[-1]) for s in variants}
        best: list[tuple[int, dict]] = []
        for line in reversed(data.splitlines()):
            candidate = (
                line if han else unicodedata.normalize("NFKC", line.decode("utf-8", errors="replace")).lower()
            )
            if b"\\u" not in line and not any(a in candidate and b in candidate for a, b in ends):
                continue
            if not (row := _record(line, cutoff)):
                continue
            text = "\n".join(_plain(row[key]) for key in fields)
            if score := sum(any(word in text for word in group) for group in forms):
                best.append((score, row))
                best.sort(key=lambda item: item[0], reverse=True)
                del best[_LIMIT:]
                if len(best) == _LIMIT and best[-1][0] == len(terms):
                    break
        return [
            {**_metadata(row), **{key: _snippet(row[key], variants) for key in fields}} for _, row in best
        ]

    def _notes(self, now: dt.datetime, *, prune: bool = True) -> list[dict]:
        """持锁读写。拒绝覆盖损坏或异常膨胀的笔记文件，防止一次写入丢失长期记忆。"""
        try:
            with self.notes_path.open("rb") as f:
                raw = f.read(128 * 1024 + 1)
        except FileNotFoundError:
            return []
        if len(raw) > 128 * 1024:
            raise ValueError("Live notes file too large")
        notes = []
        ids = set()
        expired = False
        for line in raw.splitlines():
            note = json.loads(line)
            if (
                not isinstance(note, dict)
                or not isinstance(note.get("id"), str)
                or not re.fullmatch(r"m[a-z0-9]{1,16}", note["id"])
                or note["id"] in ids
                or not isinstance(note.get("content"), str)
                or not 1 <= len(note["content"]) <= NOTE_CHARS
                or "expires_at" not in note
            ):
                raise ValueError("Invalid Live note")
            ids.add(note["id"])
            note["content"].encode()
            expiry = note["expires_at"]
            if expiry is not None:
                if not isinstance(expiry, str):
                    raise ValueError("Invalid Live note expiry")
                stamp = dt.datetime.fromisoformat(expiry)
                if (stamp.tzinfo is None) != (now.tzinfo is None):
                    raise ValueError("Incompatible Live note timezone")
                if stamp <= now:
                    expired = True
                    continue
                expiry = stamp.isoformat(timespec="seconds")
            notes.append({"id": note["id"], "content": note["content"], "expires_at": expiry})
        if expired and prune:
            _replace(self.notes_path, b"".join(map(_line, notes)))
        return notes

    def active(self, now: dt.datetime) -> list[dict]:
        """返回能放进两类预算的最新笔记。配置缩小时也不自动删除长期记忆。"""
        if not self.enabled:
            return []
        with self._access():
            notes = self._notes(now)
        short = [n for n in notes if n["expires_at"] is not None]
        long = [n for n in notes if n["expires_at"] is None]
        return _fit(short, self.config.short_chars) + _fit(long, self.config.long_chars)

    def update(
        self,
        now: dt.datetime,
        *,
        op: str,
        note_id: str | None = None,
        scope: str | None = None,
        content: str | None = None,
        explicit: bool = False,
        cancelled: threading.Event | None = None,
        preview: bool = False,
        expected: dict | None = None,
    ) -> dict:
        """预检仅返回本地快照（{} 表示新增）。确认时在同一把锁内核对目标并写入。"""
        if not self.enabled or op not in ("save", "forget"):
            raise MemoryRequestError("Invalid memory operation.")
        if note_id is not None and (not isinstance(note_id, str) or not note_id):
            raise MemoryRequestError("Use an existing memory ID.")
        if op == "forget":
            if not explicit or not note_id or content is not None or scope is not None:
                raise MemoryRequestError("Forgetting requires an explicit request and only the note ID.")
        else:
            if scope not in ("short", "long") or (scope == "long" and not explicit):
                raise MemoryRequestError("Use short memory unless the user explicitly requested saving.")
            if not isinstance(content, str) or len(content) > NOTE_CHARS or not _plain(content):
                raise MemoryRequestError("Use a short, nonempty memory.")
            content = " ".join(content.split())
        with self._access():
            notes = self._notes(now, prune=not preview)
            if note_id is None:
                note_id = next((n["id"] for n in notes if n["content"] == content), None)
            old = next((n for n in notes if n["id"] == note_id), None)
            if note_id and old is None:
                raise MemoryRequestError("Unknown or expired memory ID.")
            if expected is not None and expected != (old or {}):
                raise MemoryRequestError("Memory changed while waiting for confirmation.")
            if old:
                if old["expires_at"] is None and not explicit:
                    raise MemoryRequestError("An explicit request is required to change long memory.")
                notes.remove(old)
            if op == "forget":
                result = {"id": note_id, "forgotten": True}
            else:
                short = scope == "short"
                budget = self.config.short_chars if short else self.config.long_chars
                if len(content) > budget:
                    raise MemoryRequestError("Memory too long for the configured capacity.")
                expiry = now + dt.timedelta(hours=self.config.short_hours) if short else None
                result = {
                    "id": note_id or "m" + secrets.token_hex(4),
                    "expires_at": expiry.isoformat(timespec="seconds") if expiry else None,
                }
                notes.append({**result, "content": content})
                group = [n for n in notes if (n["expires_at"] is not None) == short]
                kept = _fit(group, budget)
                if len(kept) != len(group):
                    if not short:
                        raise MemoryFull("Long memory is full. Ask the user what to forget.")
                    notes = [n for n in notes if n["expires_at"] is None] + kept
            if cancelled is not None and cancelled.is_set():
                raise MemoryRequestError("Memory update cancelled.")
            if preview:
                return old or {}
            _replace(self.notes_path, b"".join(map(_line, notes)))
            return result


def _fit(notes: list[dict], budget: int) -> list[dict]:
    kept = []
    for note in reversed(notes[-_NOTE_LIMIT:]):
        budget -= len(note["content"])
        if budget < 0:
            break
        kept.append(note)
    return kept[::-1]


def _metadata(row: dict) -> dict:
    return {key: row[key] for key in ("at", "kind") if key in row}
