"""声纹匹配、跨唤醒隔离、个人记忆工具及档案删除。"""

import asyncio
import datetime as dt
import json
import os
from concurrent.futures import Future

import numpy as np
import pytest

from catman_io.config import Config, ConfigError
from catman_io.responder import build_responder
from catman_io.stream.memory import LiveMemory, MemoryRequestError, keywords
from catman_io.stream.session import LiveSession
from catman_io.voiceprint.profiles import Member, Profiles
from catman_io.voiceprint.protocol import DIM, encode
from catman_io.voiceprint.remote import Match
from catman_io.voiceprint.session import WakeSession
from tests.test_live import FakeSocket, ask, call, make_turn, speech, timers, transcript
from tests.test_live_memory import saved

NOW = dt.datetime(2026, 8, 12, 21, 45, tzinfo=dt.timezone(dt.timedelta(hours=8)))
A, B, C = np.eye(DIM, dtype=np.float32)[:3]


@pytest.fixture
def users(tmp_path):
    cfg = Config(data_dir=str(tmp_path))
    cfg.live.memory.enabled = cfg.live.enabled = cfg.voiceprint.enabled = True
    cfg.live.response_timeout = 1
    profiles = Profiles(cfg)
    a = profiles.save("阿橙", [A] * 3)
    b = profiles.save("小竹", [B] * 3)
    return cfg, profiles, a, b


def bound(member):
    future = Future()
    future.set_result(Match(member, 1))
    wake = WakeSession(future)
    assert wake.resolve(1) == member
    return wake


def live(cfg):
    responder = build_responder(cfg)
    responder.ctx.now = lambda: NOW
    return LiveSession(responder, FakeSocket())


def test_default_off_requires_explicit_endpoint_and_valid_thresholds(tmp_path):
    assert not Config().voiceprint.enabled
    path = tmp_path / "config.yaml"
    for entry in ["enabled: true", "threshold: 0", "margin: 1.2", "timeout: -2", "token: literal"]:
        path.write_text(f"voiceprint:\n  {entry}\n")
        with pytest.raises(ConfigError):
            Config.load(path)
    path.write_text("voiceprint:\n  enabled: true\n  url: http://localhost:8767/v1/speaker\n")
    assert Config.load(path).voiceprint.enabled


def test_cosine_threshold_margin_permissions_and_model_version(users):
    cfg, profiles, a, b = users
    assert Profiles(cfg).match(3 * A) == a
    assert profiles.match(B * 0.25) == b
    assert profiles.match(-A) is None
    assert profiles.match(A + B * 0.97) is None
    assert profiles.match(A * 0.54 + C * 0.85) is None
    assert profiles.match(A + B * 0.7) == a
    path = profiles.root / a.key / "profile.json"
    if os.name == "posix":
        for item in (path, path.parent, profiles.root):
            assert item.stat().st_mode & 0o077 == 0
    data = json.loads(path.read_text())
    assert set(data) == {"model", "template", "revision", "name"}
    assert a.name not in str(path)
    data["model"] = "past-version"
    path.write_text(json.dumps(data))
    assert not profiles.match(A) and profiles.match(B) == b
    assert profiles.save(a.name, [C] * 3, previous=a).key == a.key


@pytest.mark.parametrize("name", ["", "../x", "a\nb", "x" * 17, "A/B", "\u200b"])
def test_member_identity_does_not_accept_paths_or_control_chars(users, name):
    cfg, profiles, a, _ = users
    with pytest.raises(ValueError):
        profiles.save(name, None, previous=a)
    with pytest.raises(ValueError):
        Member("../", "阿竹", a.revision)
    assert Profiles(cfg).match(A) == a


def test_atomic_changes_reject_stale_races_duplicates_and_inconsistent_samples(users, monkeypatch):
    cfg, profiles, a, b = users
    for name, samples in [
        (b.name, [C] * 3),
        ("阿青", [C]),
        ("阿青", [C, C, B]),
        ("阿青", [A] * 3),
        ("阿青", [np.zeros(DIM)] * 3),
    ]:
        with pytest.raises(ValueError):
            profiles.save(name, samples)
    assert profiles.match(A) == a
    with monkeypatch.context() as mp:
        mp.setattr("pathlib.Path.replace", lambda *_: (_ for _ in ()).throw(OSError("disk full")))
        with pytest.raises(OSError):
            profiles.save("阿青", [C] * 3, previous=a)
    assert profiles.match(A) == a
    m = LiveMemory(cfg, a)
    m.remember(saved("下次練習飲茶"), "ok", NOW)
    m.update(NOW, op="save", scope="short", content="練飲茶")
    renamed = profiles.save("阿青", None, previous=a)
    assert renamed.key == a.key and profiles.match(A) == renamed
    with pytest.raises(ValueError):
        profiles.delete(a)
    changed = profiles.save(renamed.name, [C] * 3, previous=renamed)
    assert profiles.match(A) is None and profiles.match(C) == changed
    current = LiveMemory(cfg, changed)
    assert current.search(keywords("飲茶"), NOW)
    assert current.active(NOW)[0]["content"] == "練飲茶"
    profiles.delete(changed)
    current.remember(saved("遲到"), "ok", NOW)
    with pytest.raises(OSError):
        current.update(NOW, op="save", scope="short", content="遲到")
    assert not current.path.parent.exists() and profiles.members() == [b]


def test_private_stores_never_migrate_shared_history_or_use_other_members_files(users):
    cfg, _, a, b = users
    shared = cfg.data_path / "memory.jsonl"
    shared.write_text(json.dumps({"at": NOW.isoformat(), "user": "舊檔", "assistant": "舊資料"}))
    alice, bob, guest = LiveMemory(cfg, a), LiveMemory(cfg, b), LiveMemory(cfg)
    alice.remember(saved("我隻貓叫芒果"), "ok", NOW)
    note = alice.update(NOW, op="save", scope="long", content="愛飲奶茶", explicit=True)
    bob.remember(saved("我隻貓叫豆豆"), "ok", NOW)
    bob.update(NOW, op="save", scope="short", content="學講早晨")
    guest.remember(saved("唔應該記低"), "ok", NOW)
    assert not guest.enabled and guest.active(NOW) == guest.recent(NOW, 3) == []
    assert guest.search(set(), NOW, pattern="貓") == []
    with pytest.raises(MemoryRequestError):
        guest.update(NOW, op="save", scope="short", content="訪客")
    with pytest.raises(MemoryRequestError):
        bob.update(NOW, op="forget", note_id=note["id"], explicit=True)
    assert "奶茶" in str(alice.active(NOW)) and "奶茶" not in str(bob.active(NOW))
    assert alice.search(set(), NOW, pattern="芒果|豆豆")[0]["user"] == "我隻貓叫芒果"
    assert bob.search(keywords("芒果 舊檔"), NOW) == []
    assert not guest.path.parent.exists() and shared.exists()
    assert not (cfg.data_path / "history.jsonl").exists()
    bob.path.unlink()
    bob.path.symlink_to(alice.path)
    with pytest.raises(OSError):
        bob.recent(NOW, 3)


def test_live_reconnect_keeps_only_current_wake_and_refreshes_guest_connections(users):
    cfg, _, a, b = users
    ma, mb = LiveMemory(cfg, a), LiveMemory(cfg, b)
    ma.update(NOW, op="save", scope="long", content="愛飲奶茶", explicit=True)
    mb.remember(saved("小狗叫波波"), "ok", NOW)
    session = live(cfg)
    first = bound(a)

    async def run():
        await ask(
            session,
            *transcript("想學點餸"),
            speech("試下飲茶", "chat", "yue"),
            turn=make_turn(1, wake_session=first),
        )
        prompt, tools, seed = session.socket.created[0]
        assert "阿橙" in prompt and NOW.isoformat() in prompt and "插嘴" in prompt
        assert "愛飲奶茶" in seed and "波波" not in seed
        assert a.key not in prompt + seed and encode(A) not in prompt + seed
        assert "memory_update" in {t["name"] for t in tools}
        assert not any("member" in t["name"] for t in tools)
        await session.start(make_turn(2, wake_session=first, barge_in=True))
        assert len(session.socket.created) == 1
        session.reconnect = True
        await session.start(make_turn(3, wake_session=first, followup=True))
        assert len(session.socket.created) == 2
        assert "試下飲茶" in session.socket.created[-1][2]
        session.practice = True
        await session.start(make_turn(4, wake_session=bound(b)))
        assert not session.history and not session.practice
        prompt, _, seed = session.socket.created[-1]
        assert "小竹" in prompt and "波波" in seed
        assert all(word not in prompt + seed for word in ("阿橙", "試下飲茶", "愛飲奶茶"))
        for i in [5, 6]:
            await session.start(make_turn(i, wake_session=bound(None)))
            prompt, tools, seed = session.socket.created[-1]
            assert not seed and "小竹" not in prompt and "阿橙" not in prompt
            assert not {"history_search", "memory_update"} & {t["name"] for t in tools}
            assert not session.history
            session.history.append({"user": "秘密", "assistant": "好"})
        assert len(session.socket.created) == 5

    asyncio.run(run())


def test_no_cross_wake_confirmation_and_no_member_management_by_tools(users):
    cfg, profiles, a, _ = users
    session = live(cfg)

    async def run():
        await ask(
            session, *transcript("計時五分鐘"), call(duration=300), turn=make_turn(1, wake_session=bound(a))
        )
        assert session.confirmation
        t = make_turn(2, followup=True, wake_session=bound(None), info={"asr_text": "確認"})
        await session.start(t)
        assert session.confirmation is None and session.pending is None
        await session._turn_tools(t).call(call("confirm_action", accept=True))
        assert not timers(session)
        for member, name, args in [
            (None, "history_search", {"query": "舊資料"}),
            (None, "memory_update", {"op": "save", "scope": "short", "content": "插話"}),
            (a, "member_rename", {"name": "阿強"}),
            (a, "memory_update", {"op": "save", "scope": "short", "content": "用戶叫阿強"}),
            (a, "memory_update", {"op": "save", "scope": "short", "content": "學飲茶", "member": "other"}),
            (a, "history_search", {"query": "飲茶", "member": "other"}),
        ]:
            t = make_turn(3, wake_session=bound(member), info={"asr_text": "上次點樣學叫餸"})
            await session.start(t)
            event = call(name)
            event["arguments"].update(args)
            result = await session._turn_tools(t).call(event)
            assert not result.result["ok"], (name, args, result)
        assert profiles.match(A) == a and not LiveMemory(cfg, a).active(NOW)

    asyncio.run(run())


@pytest.mark.parametrize(
    "heard,note",
    [
        ("最近想繼續學叫餸", "用户叫阿強"),
        ("最近想繼續學叫餸", "用戶叫阿強"),
        ("例如我最鍾意飲咖啡", "最鍾意飲咖啡"),
        ("佢話最鍾意飲茶", "最鍾意飲茶"),
        ("我哋試吓角色扮演", "喜歡芋頭"),
    ],
)
def test_uncertain_ownership_or_identity_notes_are_rejected(users, heard, note):
    cfg, _, a, _ = users
    session = live(cfg)
    t = make_turn(1, wake_session=bound(a), info={"asr_text": heard})

    async def run():
        await session.start(t)
        event = call("memory_update", op="save", scope="short", content=note)
        result = await session._turn_tools(t).call(event)
        assert not result.result["ok"] and not session.memory.active(NOW)

    asyncio.run(run())


def test_learning_progress_survives_the_next_wake_of_same_member_only(users):
    cfg, _, a, b = users
    session = live(cfg)

    async def run():
        t = make_turn(1, wake_session=bound(a))
        await ask(
            session,
            *transcript("下次我想繼續學茶餐廳點餐"),
            call("memory_update", op="save", scope="short", content="下次學叫飲品"),
            speech("好呀", "chat", "yue"),
            turn=t,
        )
        assert session.memory.active(NOW)[0]["content"] == "下次學叫飲品"
        for i, subject in enumerate((b, None, a), 2):
            await session.start(make_turn(i, wake_session=bound(subject)))
            assert ("下次學叫飲品" in session.socket.created[-1][2]) == (subject == a)

    asyncio.run(run())
