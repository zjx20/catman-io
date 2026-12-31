"""设备私有的成员目录。名字只作显示，路径和版本都是本机生成的随机编号。"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import tempfile
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from catman_io.config import Config

from .protocol import MODEL, decode, encode, normalize

_KEY = re.compile("[0-9a-f]{32}")
SAMPLES = 3


@dataclass(frozen=True)
class Member:
    key: str
    name: str
    revision: str

    def __post_init__(self) -> None:
        if not _KEY.fullmatch(self.key) or not _KEY.fullmatch(self.revision):
            raise ValueError("invalid member ID")
        if not valid_name(self.name):
            raise ValueError("invalid member name")


def valid_name(name: str) -> bool:
    return (
        isinstance(name, str)
        and 1 <= len(name) <= 16
        and name == name.strip()
        and all(c.isalpha() or c == " " for c in name)
        and unicodedata.normalize("NFKC", name) == name
    )


def _write(path: Path, record: dict) -> None:
    out = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(out.name)
    try:
        with out:
            out.write(json.dumps(record, ensure_ascii=False).encode())
            out.flush()
            os.fsync(out.fileno())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


class Profiles:
    def __init__(self, cfg: Config):
        self.root = cfg.data_path / "profiles"
        self.cfg = cfg.voiceprint

    @contextmanager
    def lock(self, *, exclusive: bool = False):
        """设备 CLI、语音技能与各网页会话共用。只在文件访问时持锁，不跨网络或语音等待。"""
        import fcntl

        if self.root.is_symlink():
            raise ValueError("invalid profile directory")
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
            yield
        finally:
            os.close(fd)

    def _read(self, key: str) -> tuple[Member, np.ndarray | None]:
        path = self.root / key / "profile.json"
        if not _KEY.fullmatch(key) or path.parent.is_symlink() or path.is_symlink():
            raise ValueError("invalid profile path")
        with path.open("rb") as source:
            data = json.loads(source.read(8192))
        member = Member(key, data["name"], data["revision"])
        return member, decode(data["template"]) if data["model"] == MODEL else None

    def _entries(self):
        for p in self.root.iterdir():
            if _KEY.fullmatch(p.name):
                yield self._read(p.name)

    def members(self) -> list[Member]:
        with self.lock():
            return [member for member, _ in self._entries()]

    @contextmanager
    def access(self, member: Member):
        """后台回合不能在管理员删除后重建文件，也不能向已经改过的档案写入。"""
        with self.lock():
            try:
                current, template = self._read(member.key)
                if current != member or template is None:
                    raise ValueError
            except (ValueError, TypeError, KeyError, RecursionError):
                raise OSError("member no longer available") from None
            yield

    def match(self, vector: np.ndarray) -> Member | None:
        vector = normalize(vector)
        with self.lock():
            scores = [
                (float(vector @ template), member)
                for member, template in self._entries()
                if template is not None
            ]
        scores.sort(key=lambda pair: pair[0], reverse=True)
        if not scores or scores[0][0] < self.cfg.threshold:
            return None
        if len(scores) > 1 and scores[0][0] - scores[1][0] < self.cfg.margin:
            return None
        return scores[0][1]

    def consistent(self, samples: list[np.ndarray], candidate: np.ndarray) -> bool:
        return all(float(normalize(v) @ normalize(candidate)) >= self.cfg.threshold for v in samples)

    def save(self, name: str, samples: list[np.ndarray] | None, *, previous: Member | None = None) -> Member:
        """新建或重录必须有三段相互一致的样本。单独改名保留原模板。"""
        key = previous.key if previous else secrets.token_hex(16)
        member = Member(key, name, secrets.token_hex(16))
        with self.lock(exclusive=True):
            original = None
            if previous is not None:
                current, original = self._read(key)
                if current != previous:
                    raise ValueError("stale member")
            if samples is None:
                if original is None:
                    raise ValueError("missing speaker template")
                template = original
            else:
                if len(samples) != SAMPLES or not all(
                    self.consistent(samples[:i], vector) for i, vector in enumerate(samples)
                ):
                    raise ValueError("inconsistent enrollment")
                template = normalize(np.mean([normalize(v) for v in samples], axis=0))
            for existing, vector in self._entries():
                if existing.key == key:
                    continue
                if existing.name.casefold() == name.casefold():
                    raise ValueError("duplicate member name")
                if (
                    samples is not None
                    and vector is not None
                    and float(template @ vector) >= self.cfg.threshold
                ):
                    raise ValueError("duplicate speaker")
            record = dict(name=name, revision=member.revision, model=MODEL, template=encode(template))
            folder = self.root / key
            if previous:
                _write(folder / "profile.json", record)
            else:
                with tempfile.TemporaryDirectory(dir=self.root) as tmp:
                    _write(Path(tmp) / "profile.json", record)
                    Path(tmp).rename(folder)
            return member

    def delete(self, previous: Member) -> None:
        """先使整个成员目录不可见，再删除该成员的模板、历史和笔记。"""
        with self.lock(exclusive=True):
            if self._read(previous.key)[0] != previous:
                raise ValueError("stale member")
            removed = self.root / (".deleted-" + secrets.token_hex(16))
            (self.root / previous.key).rename(removed)
            shutil.rmtree(removed)
