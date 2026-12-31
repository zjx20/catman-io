"""跨会话记忆只使用临时目录和假连接，不接触用户录音、密钥或外部服务。"""

import asyncio
import datetime as dt
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from catman_io.config import Config
from catman_io.dialog import Turn
from catman_io.responder import build_responder
from catman_io.stream.memory import LiveMemory, MemoryRequestError, keywords
from catman_io.stream.session import LiveSession
from catman_io.stream.tools import setup
from tests.test_live import FakeSocket, approve, ask, call, make_turn, results, speech, timers, transcript

NOW = dt.datetime(2026, 2, 14, 21, 45)


@pytest.fixture
def cfg(tmp_path):
    cfg = Config(data_dir=str(tmp_path))
    cfg.live.enabled = cfg.live.memory.enabled = True
    cfg.journal.enabled = False
    return cfg


def saved(user="我屋企只猫叫芒果。", assistant="記住喇。", **kwargs):
    t = Turn("t", 1, **kwargs)
    t.info.update(asr_text=user, reply_text=assistant, slots={"secret": "private"}, live_progress=True)
    return t


def test_config_and_opt_in(tmp_path):
    cfg = Config.load("config.live.yaml")
    assert cfg.live.max_turns == 0
    assert cfg.live.memory.enabled and not cfg.journal.enabled and not cfg.journal.save_audio
    assert cfg.live.memory.max_bytes == 1048576 and cfg.live.memory.keep_days == 30
    cfg = Config(data_dir=str(tmp_path))
    cfg.live.enabled = True
    memory = LiveMemory(cfg)
    memory.remember(saved(), "ok", NOW)
    assert not memory.path.exists()
    session = LiveSession(build_responder(cfg), FakeSocket())
    prompt, tools = setup(session.responder, session.rules)
    assert all(
        name not in prompt and name not in {t["name"] for t in tools}
        for name in ("history_search", "memory_update")
    )
    assert memory.active(NOW) == memory.recent(NOW, 3) == []
    with pytest.raises(MemoryRequestError):
        memory.update(NOW, op="save", content="不應寫入", scope="short")
    assert not memory.notes_path.exists()


def test_file_is_utf8_text_only_and_shared_across_restarts(cfg):
    m = LiveMemory(cfg)
    m.remember(saved("你記唔記得\n我隻猫？", "佢叫芒果。"), "ok", NOW)
    raw = m.path.read_text("utf-8")
    assert "芒果" in raw and len(raw.splitlines()) == 1
    row = {"at": NOW.isoformat(), "user": "你記唔記得\n我隻猫？", "assistant": "佢叫芒果。"}
    assert json.loads(raw) == row
    if os.name == "posix":
        assert m.path.stat().st_mode & 0o777 == 0o600
    another = LiveMemory(cfg)
    assert another.search(keywords("貓"), NOW) == [row]
    assert another.search(keywords("芒果"), NOW) == [row]
    assert not another.search(keywords("private"), NOW)
    cfg.live.memory.enabled = False
    assert not another.search(keywords("芒果"), NOW)
    another.remember(saved(), "ok", NOW)
    assert m.path.read_text("utf-8") == raw


def test_only_final_voice_turns_are_saved(cfg):
    m = LiveMemory(cfg)
    for status in ("empty", "no_speech", "cancelled", "error", "timeout"):
        m.remember(saved(), status, NOW)
    cancelled = saved()
    cancelled.cancelled.set()
    for t in (
        saved(" "),
        saved(assistant=""),
        saved(kind="alarm"),
        saved(forced_end=True),
        cancelled,
        saved(info={"error": "failed"}),
        saved(info={"action_ok": False}),
        saved(info={"ok": False}),
        saved(info={"intent": "history.search"}),
        saved(info={"intent": "unclear"}),
    ):
        m.remember(t, "ok", NOW)
    assert not m.path.exists()


def test_match_multiple_words_then_recency_snippets_and_limit(cfg):
    m = LiveMemory(cfg)
    m.remember(saved("我隻貓叫 Mochi", "答" * 280 + "芒果"), "ok", NOW)
    for n in range(6):
        m.remember(saved(f"貓{n}"), "ok", NOW)
    hits = m.search(keywords("猫、ＭＯＣＨＩ 芒果"), NOW)
    assert [r["user"] for r in hits] == ["我隻貓叫 Mochi", "貓5", "貓4"]
    assert all(len(r["assistant"]) <= 120 for r in hits) and "芒果" in hits[0]["assistant"]
    assert not m.search(keywords(".*"), NOW)
    assert not m.search(keywords("大象"), NOW)


def test_keyword_filter_keeps_case_width_punctuation_and_escaped_text(cfg):
    m = LiveMemory(cfg)
    m.remember(saved("手機，殼係 Ｍｏｃｈｉ 呢個品牌。"), "ok", NOW)
    assert m.search(keywords("手机壳"), NOW) == m.search(keywords("mOcHI"), NOW)
    assert m.search(keywords("Mochi"), NOW)[0]["user"].startswith("手機")
    assert not m.search(keywords("手機保護殼"), NOW)
    row = {"at": NOW.isoformat(), "user": "我只猫叫小米。", "assistant": "好呀。", "token": "private"}
    with m.path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    [hit] = m.search(keywords("貓"), NOW)
    assert hit["user"] == row["user"] and "token" not in hit


def test_prunes_inactive_days_and_damaged_lines_on_first_access(cfg):
    cfg.live.memory.keep_days = 2
    m = LiveMemory(cfg)
    m.remember(saved("舊貓"), "ok", NOW - dt.timedelta(days=2))
    m.remember(saved("新貓"), "ok", NOW - dt.timedelta(days=1))
    with m.path.open("ab") as f:
        f.write(b'[]\n{"at":null}\n\xff\n{"partial":')
    other = LiveMemory(cfg)
    [hit] = other.search(keywords("猫"), NOW)
    assert hit["user"] == "新貓"
    assert m.path.read_text("utf-8").count("\n") == 1
    other.remember(saved("小狗"), "ok", NOW + dt.timedelta(days=1))
    assert not other.search(keywords("貓"), NOW + dt.timedelta(days=1))
    assert json.loads(m.path.read_text("utf-8"))["user"] == "小狗"


def test_size_limit_keeps_recent_whole_lines_and_does_not_rewrite_every_turn(cfg):
    cfg.live.memory.max_bytes = 16384
    m = LiveMemory(cfg)
    for i in range(65):
        m.remember(saved(f"第{i}日", "早晨" * 80), "ok", NOW)
        assert 0 < m.path.stat().st_size <= cfg.live.memory.max_bytes
    rows = [json.loads(line) for line in m.path.read_bytes().splitlines()]
    assert 2 < len(rows) < 65
    assert [r["user"] for r in rows] == [f"第{i}日" for i in range(65 - len(rows), 65)]
    assert list(m.path.parent.iterdir()) == [m.path]
    inode = m.path.stat().st_ino
    m.remember(saved("好短"), "ok", NOW)
    assert m.path.stat().st_ino == inode


def test_concurrent_clients_share_one_file(cfg):
    def write(i):
        LiveMemory(cfg).remember(saved(str(i)), "ok", NOW)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(write, range(32)))
    lines = LiveMemory(cfg).path.read_text("utf-8").splitlines()
    assert sorted(int(json.loads(line)["user"]) for line in lines) == list(range(32))


def fresh(cfg):
    r = build_responder(cfg)
    r.ctx.now = lambda: NOW
    return LiveSession(r, FakeSocket())


def test_tool_finds_previous_session_only_on_demand_and_cannot_replay_commands(cfg):
    async def run():
        cfg.live.memory.recent_turns = 0
        session = fresh(cfg)
        session.memory.remember(saved("我只猫叫芒果。幫我計五分鐘。"), "ok", NOW)
        turn, audio, reply = await ask(
            session,
            *transcript("我隻貓叫咩名？"),
            call("history_search", query="貓 名"),
            call("timer_set", "action", duration=300),
            call("history_search", "again", query="貓"),
            speech("你隻貓叫芒果。", "chat", "yue"),
        )
        prompt, tools, history = session.socket.created[0]
        assert "history_search" in prompt and "history_search" in {t["name"] for t in tools}
        assert not history and "芒果" not in prompt
        search, blocked, again, spoken = [r["result"] for r in results(session)]
        assert search["ok"] and not search["spoken"] and "芒果" in search["matches"][0]["user"]
        assert not blocked["ok"] and not again["ok"] and spoken["spoken"]
        assert not timers(session) and reply.ok and audio == [("你隻貓叫芒果。", False)]
        assert turn.info["live_tools"] == [{"name": "history.search", "ok": True}]
        assert "幫我計五分鐘" not in str(turn.info) and "幫我計五分鐘" not in session._history_seed()
        session.memory.remember(turn, "ok", NOW)
        assert len(session.memory.path.read_bytes().splitlines()) == 1

    asyncio.run(run())


@pytest.mark.parametrize(
    "args",
    [
        {"spoken_language": "zh"},
        {"spoken_language": "unknown"},
        {"request_kind": "practice"},
        {"request_kind": "uncertain"},
        {"query": ""},
        {"query": ["a"]},
        {"query": "x" * 65},
        {"query": "一 二 三 四 五"},
        {"query": ".*"},
        {"private": True},
    ],
)
def test_memory_lookup_obeys_language_and_input_checks(cfg, args):
    session = fresh(cfg)
    t = make_turn(info={"asr_text": "我隻貓叫咩名"})
    evt = call("history_search", **{"query": "貓", **args})
    assert not asyncio.run(session._turn_tools(t).call(evt)).result["ok"]
    assert not session.memory.path.exists()


@pytest.mark.parametrize(
    ("text", "practice", "incomplete", "forced"),
    [
        ("你記唔記得我隻貓叫咩名，呢句講得啱唔啱？", False, False, False),
        ("你記唔記得我隻貓叫咩名？", True, False, False),
        ("你記唔記得", False, True, False),
        ("你記唔記得", False, False, True),
        ("", False, False, False),
    ],
)
def test_no_memory_read_for_imitation_or_incomplete_speech(
    cfg, monkeypatch, text, practice, incomplete, forced
):
    s = fresh(cfg)
    monkeypatch.setattr(s.memory, "search", lambda *a: pytest.fail("unexpected memory read"))
    s.practice = practice
    t = make_turn(info={"asr_text": text}, forced_end=forced)
    evt = call("history_search", query="貓")
    evt["input_incomplete"] = incomplete
    assert not asyncio.run(s._turn_tools(t).call(evt)).result["ok"]
    assert t.info["live_blocked"] and "live_tools" not in t.info


def test_tutor_can_recall_lessons_and_empty_search_is_explicit(cfg):
    async def run():
        cfg.live.mode = "tutor"
        s = fresh(cfg)
        assert [t["name"] for t in setup(s.responder, s.rules)[1]] == [
            "speak",
            "history_search",
            "memory_update",
            "confirm_action",
        ]
        t = make_turn(info={"asr_text": "上次練習咗點問路？"})
        tools = s._turn_tools(t)
        reply = await tools.call(call("history_search", query="問路"))
        assert reply.result == {"ok": True, "spoken": False, "matches": []}
        assert not (await tools.call(call("timer_set", "timer", duration=30))).result["ok"]
        assert not timers(s)

    asyncio.run(run())


def test_storage_failure_is_nonfatal_and_does_not_log_contents(cfg, caplog):
    s = fresh(cfg)
    s.memory.path.mkdir()
    s.memory.remember(saved("私人錄音"), "ok", NOW)
    tool = s._turn_tools(make_turn(info={"asr_text": "私人錄音"}))
    result = asyncio.run(tool.call(call("history_search", query="私人錄音")))
    assert not result.result["ok"] and "私人錄音" not in caplog.text
    assert "Live history write failed" in caplog.text and "Live history.search failed" in caplog.text


def test_cold_start_sends_only_timestamped_recent_chat_as_silent_history(cfg):
    m = LiveMemory(cfg)
    for i in range(5):
        m.remember(saved(f"今日學第{i}課", f"學到第{i}節。"), "ok", NOW - dt.timedelta(minutes=5 - i))
    m.remember(saved("設定計時", info={"action": "builtin.timer"}), "ok", NOW)
    m.remember(saved("請記住暗號", info={"intent": "memory.update"}), "ok", NOW)
    session = fresh(cfg)
    asyncio.run(session.start(make_turn()))
    instruction, tools, seed = session.socket.created[0]
    assert {"history_search", "memory_update"} <= {t["name"] for t in tools}
    assert "只供參考" in instruction and "唔係今次要求" in instruction and "學到" not in instruction
    label, content = seed.split("\n", 1)
    assert "歷史聊天記錄" in label and "只供參考" in label and "唔係用戶今次嘅要求" in label
    rows = json.loads(content)
    assert [r["user"] for r in rows] == ["今日學第2課", "今日學第3課", "今日學第4課"]
    assert rows[-1]["at"] == "2026-02-14T21:44:00"
    assert not session.history and not session.socket.sent and not timers(session)
    assert m.search(keywords("設定"), NOW)[0]["kind"] == "command"


def test_recent_is_bounded_by_time_bytes_and_json_budget_even_before_pruning(cfg):
    m = LiveMemory(cfg)
    m.remember(saved("過期"), "ok", NOW - dt.timedelta(hours=24, seconds=1))
    m.remember(saved("剛好一日"), "ok", NOW - dt.timedelta(hours=24))
    m.remember(saved("之前"), "ok", NOW - dt.timedelta(seconds=1))
    m.remember(saved("最新\n一輪"), "ok", NOW)
    m.remember(saved("未來"), "ok", NOW + dt.timedelta(hours=1))
    with m.path.open("ab") as f:
        f.write(b'{"partial":')
    cfg.live.memory.recent_turns = 8
    assert [r["user"] for r in m.recent(NOW, 8)] == ["剛好一日", "之前", "最新\n一輪"]
    assert [r["user"] for r in m.recent(NOW, 1)] == ["最新\n一輪"]
    assert "未來" not in fresh(cfg)._history_seed()
    cfg.live.memory.recent_chars = 122
    seed = fresh(cfg)._history_seed()
    assert len(seed) <= 122 and json.loads(seed.split("\n")[1]) == m.recent(NOW, 1)
    cfg.live.memory.recent_chars = 20
    assert not fresh(cfg)._history_seed()
    cfg.live.memory.recent_chars = 1500
    cfg.live.memory.keep_days = 1
    assert "剛好一日" not in fresh(cfg)._history_seed()


def test_legacy_history_is_renamed_once_and_only_known_fields_are_sent(cfg):
    m = LiveMemory(cfg)
    legacy = m.path.with_name("memory.jsonl")
    row = {"at": NOW.isoformat(), "user": "之前", "assistant": "好", "token": "private"}
    legacy.write_bytes(b"x" * 70000 + b"\n" + json.dumps(row).encode() + b"\n")
    seed = fresh(cfg)._history_seed()
    assert "之前" in seed and "private" not in seed and not legacy.exists()
    assert m.path.name == "history.jsonl" and m.path.stat().st_size > 70000
    assert m.search(keywords("之前"), NOW) and m.path.stat().st_size < 1024
    legacy.write_text("do not overwrite", "utf-8")
    assert "之前" in fresh(cfg)._history_seed() and legacy.read_text() == "do not overwrite"


def test_same_session_reconnect_uses_current_turns_once_but_reset_reloads_disk(cfg):
    async def run():
        s = fresh(cfg)
        s.memory.update(NOW, op="save", content="上次讀粵拼", scope="short")
        s.memory.remember(saved("舊背景"), "ok", NOW)
        turn, _, _ = await ask(s, *transcript("今次講飲茶"), speech("食燒賣呀", "chat", "yue"))
        s.memory.remember(turn, "ok", NOW)
        assert "舊背景" in s.socket.created[-1][-1]
        s.reconnect = True
        await s.start(make_turn(2))
        seed = s.socket.created[-1][-1]
        assert seed.count("今次講飲茶") == seed.count("上次讀粵拼") == 1
        assert "舊背景" not in seed
        await s.close()
        await s.start(make_turn(3))
        seed = s.socket.created[-1][-1]
        assert "舊背景" in seed and seed.count("今次講飲茶") == 1
        assert not s.history

    asyncio.run(run())


@pytest.mark.parametrize("text", ["", "你好呀", "好", "五分鐘", "我今日好開心", "之前講過啲咩呀"])
def test_history_cannot_launch_an_old_timer_or_act_as_a_live_followup(cfg, text):
    s = fresh(cfg)
    s.memory.remember(saved("下次叫你幫我計五分鐘", "要計幾耐呀？"), "ok", NOW)
    s.memory.update(NOW, op="save", content="舊例句要求計五分鐘", scope="short")
    t, _, _ = asyncio.run(ask(s, *transcript(text), call(duration=300), turn=make_turn(followup=True)))
    assert t.info["live_blocked"] and not timers(s)
    assert "幫我計五分鐘" in s.socket.created[0][-1]
    assert not results(s)[0]["result"]["ok"]


def test_history_does_not_prevent_a_fresh_cantonese_command(cfg):
    s = fresh(cfg)
    s.memory.remember(saved("上次講過計三分鐘"), "ok", NOW)
    asyncio.run(ask(s, *transcript("幫我計五分鐘呀"), call(duration=300)))
    assert not timers(s)
    asyncio.run(approve(s))
    assert timers(s) == [300]


def test_short_memory_renewal_and_long_memory_survive_restart_without_history(cfg):
    m = LiveMemory(cfg)
    short = m.update(NOW, op="save", scope="short", content="練習茶餐廳點餐")
    long = m.update(NOW, op="save", scope="long", content="隻貓叫芒果", explicit=True)
    assert not m.path.exists() and m.notes_path.name == "memories.jsonl"
    if os.name == "posix":
        assert m.notes_path.stat().st_mode & 0o777 == 0o600
    assert long["expires_at"] is None and short["expires_at"] == "2026-02-15T21:45:00"
    later = NOW + dt.timedelta(hours=12)
    again = LiveMemory(cfg)
    assert len(again.active(later)) == 2
    renewed = again.update(later, op="save", scope="short", content="學到叫飲品", note_id=short["id"])
    assert renewed["id"] == short["id"] and renewed["expires_at"] == "2026-02-16T09:45:00"
    assert "點餐" not in m.notes_path.read_text()
    session = fresh(cfg)
    cfg.live.history_turns = 0
    assert "叫飲品" in session._history_seed() and "芒果" in session._history_seed()
    assert len(again.active(NOW + dt.timedelta(days=1))) == 2
    assert again.active(later + dt.timedelta(days=1)) == [{**long, "content": "隻貓叫芒果"}]
    assert "叫飲品" not in m.notes_path.read_text()
    assert "芒果" in str(LiveMemory(cfg).active(later + dt.timedelta(days=1000)))


def test_memory_deduplicates_promotes_and_forgets_with_id(cfg):
    m = LiveMemory(cfg)
    note = m.update(NOW, op="save", content="學到叫飲品", scope="short")
    other = m.update(NOW, op="save", content="學到叫飲品", scope="short")
    assert note == other and len(m.active(NOW)) == 1
    m.update(NOW, op="save", scope="long", note_id=note["id"], content="最鍾意飲奶茶", explicit=True)
    with pytest.raises(MemoryRequestError):
        m.update(NOW, op="save", scope="short", note_id=note["id"], content="烏龍茶")
    with pytest.raises(MemoryRequestError):
        m.update(NOW, op="forget", note_id=note["id"])
    assert m.active(NOW)[0]["expires_at"] is None and "烏龍" not in m.notes_path.read_text()
    assert m.update(NOW, op="forget", note_id=note["id"], explicit=True)["forgotten"]
    assert not LiveMemory(cfg).active(NOW)
    with pytest.raises(MemoryRequestError):
        m.update(NOW, op="save", note_id=note["id"], content="舊記憶", scope="short")


def test_separate_capacities_evict_old_short_but_never_silently_drop_long(cfg):
    cfg.live.memory.short_chars = cfg.live.memory.long_chars = 5
    m = LiveMemory(cfg)
    for i in range(3):
        m.update(NOW, op="save", scope="short", content=f"課{i}")
    m.update(NOW, op="save", scope="long", content="長期偏好", explicit=True)
    before = m.notes_path.read_bytes()
    with pytest.raises(MemoryRequestError, match="full"):
        m.update(NOW, op="save", scope="long", content="新嘅", explicit=True)
    assert before == m.notes_path.read_bytes()
    assert [n["content"] for n in m.active(NOW)] == ["課1", "課2", "長期偏好"]
    cfg.live.memory.long_chars = 1
    assert "長期偏好" not in fresh(cfg)._history_seed()
    assert before == m.notes_path.read_bytes()


def test_concurrent_note_updates_do_not_clobber_other_clients(cfg):
    def save(i):
        LiveMemory(cfg).update(NOW, op="save", scope="short", content=f"課{i}")

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(save, range(16)))
    notes = LiveMemory(cfg).active(NOW)
    assert {n["content"] for n in notes} == {f"課{i}" for i in range(16)}
    assert len({n["id"] for n in notes}) == 16


def test_failed_notes_io_leaves_history_available_and_does_not_leak_text(cfg, caplog):
    s = fresh(cfg)
    s.memory.remember(saved("歷史仍然可用"), "ok", NOW)
    s.memory.notes_path.write_text('{"content":"私人筆記"}\n', "utf-8")
    assert "歷史仍然可用" in s._history_seed()
    t = make_turn(info={"asr_text": "請記住私人筆記"})
    event = call("memory_update", op="save", scope="long", content="私人筆記")
    result = asyncio.run(s._turn_tools(t).call(event)).result
    assert not result["ok"] and "私人筆記" not in str(result) + caplog.text
    assert "私人筆記" in s.memory.notes_path.read_text()
    assert t.info["live_tools"] == [{"name": "memory.update", "ok": False}]


def test_regex_search_scopes_to_speaker_and_day_and_returns_the_actual_match(cfg):
    m = LiveMemory(cfg)
    m.remember(saved("貓叫芒果", "答話"), "ok", NOW - dt.timedelta(days=1))
    m.remember(saved("前" * 350 + "猫叫做阿福", "你話叫阿福"), "ok", NOW)
    m.remember(saved("咩話", "貓叫旺財"), "ok", NOW)
    pattern = r"[貓猫]叫(?:做)?(?:芒果|阿福|旺財)"
    hits = m.search(set(), NOW, pattern=pattern)
    assert len(hits) == 3 and hits[0] == {"at": NOW.isoformat(), "user": "咩話", "assistant": "貓叫旺財"}
    [hit] = m.search(set(), NOW, pattern=pattern, source="user", days=1)
    assert "阿福" in hit["user"] and len(hit["user"]) <= 120 and "assistant" not in hit
    assert not m.search(keywords("旺財"), NOW, source="user")
    assert m.search(keywords("阿福"), NOW, source="assistant") == [
        {"at": NOW.isoformat(), "assistant": "你話叫阿福"}
    ]


@pytest.mark.parametrize("pattern", ["", "(", r"(?=貓)", r"(a)\1", ".*", "a" * 129])
def test_regex_rejects_invalid_unsupported_or_unbounded_input(cfg, pattern, caplog, capfd):
    with pytest.raises(MemoryRequestError):
        LiveMemory(cfg).search(set(), NOW, pattern=pattern)
    assert not caplog.text and not capfd.readouterr().err


def test_regex_missing_dependency_can_still_use_keywords(cfg, monkeypatch):
    m = LiveMemory(cfg)
    m.remember(saved(), "ok", NOW)
    monkeypatch.setitem(sys.modules, "re2", None)
    with pytest.raises(MemoryRequestError, match="unavailable"):
        m.search(set(), NOW, pattern="貓")
    assert m.search(keywords("貓"), NOW)


def test_search_tool_exposes_regex_and_limits_query_results(cfg):
    s = fresh(cfg)
    s.memory.remember(saved("我屋企隻貓叫芒果", "好呀"), "ok", NOW)
    s.memory.remember(saved("我屋企隻貓叫啤梨", "好呀"), "ok", NOW - dt.timedelta(days=2))
    turn, _, _ = asyncio.run(
        ask(
            s,
            *transcript("我隻貓叫咩名？"),
            call("history_search", query="[猫貓].{0,4}叫", regex=True, source="user", days=1),
            call("memory_update", "bad", op="save", scope="short", content="唔應該保存"),
            speech("芒果", "chat", "yue"),
        )
    )
    search, update, spoken = [entry["result"] for entry in results(s)]
    assert search["matches"] == [{"at": NOW.isoformat(), "user": "我屋企隻貓叫芒果"}]
    assert not update["ok"] and spoken["spoken"] and not s.memory.notes_path.exists()
    assert "猫貓" not in str(turn.info) and "啤梨" not in str(turn.info)


@pytest.mark.parametrize(
    "extra",
    [
        {"regex": 1},
        {"regex": True, "query": "["},
        {"regex": True, "query": ".*"},
        {"source": "token"},
        {"days": 31},
        {"days": True},
        {"days": -1},
    ],
)
def test_invalid_history_options_are_rejected(cfg, extra):
    s = fresh(cfg)
    turn = make_turn(info={"asr_text": "我隻貓叫咩名？"})
    event = call("history_search", **{"query": "貓", **extra})
    assert not asyncio.run(s._turn_tools(turn).call(event)).result["ok"]


def test_explicit_save_then_correct_then_forget_across_new_sessions(cfg):
    async def run():
        a = fresh(cfg)
        t, _, _ = await ask(
            a,
            *transcript("我屋企只猫叫做芒果啦，唔该你帮我记住佢个名啦。"),
            call("memory_update", op="save", scope="long", content="用戶屋企隻貓叫芒果"),
            call("timer_set", "bad", duration=300),
            speech("好，記低咗喇。", "chat", "yue"),
        )
        assert not a.memory.notes_path.exists() and "芒果" not in t.info["reply_text"]
        a.memory.remember(t, "ok", NOW)
        t, _, _ = await approve(a)
        result = results(a)[-1]["result"]
        assert result["ok"] and result["spoken"] and result["expires_at"] is None
        assert t.info["reply_text"] == "好呀，我記住咗喇。"
        assert t.info["live_tools"] == [{"name": "memory.update", "ok": True}]
        assert not timers(a) and result["id"] not in str(t.info)
        a.memory.remember(t, "ok", NOW)
        b = fresh(cfg)
        assert "用戶屋企隻貓叫芒果" in b._history_seed() and "唔该你" not in b._history_seed()
        await ask(
            b,
            *transcript("幫我更新記憶，隻貓改名做布甸。"),
            call("memory_update", op="save", scope="long", content="隻貓叫布甸", id=result["id"]),
            speech("改好喇。", "chat", "yue"),
        )
        assert "芒果" in fresh(cfg)._history_seed()
        await approve(b)
        c = fresh(cfg)
        assert "布甸" in c._history_seed() and "芒果" not in c._history_seed()
        await ask(
            c,
            *transcript("唔該忘記我隻貓嘅名呀"),
            call("memory_update", op="forget", id=result["id"]),
            speech("忘記咗喇。", "chat", "yue"),
        )
        assert "布甸" in fresh(cfg)._history_seed()
        await approve(c)
        assert results(c)[-1]["result"]["forgotten"] and not fresh(cfg)._history_seed()
        assert c.memory.search(keywords("芒果"), NOW)  # 忘掉一条笔记不会擅自删聊天记录

    asyncio.run(run())


def test_proactive_short_note_and_regular_answer_can_coexist(cfg):
    s = fresh(cfg)
    t, audio, resp = asyncio.run(
        ask(
            s,
            *transcript("今日想練習茶餐廳點餐，下次再學叫飲品。"),
            call("memory_update", op="save", scope="short", content="練習茶餐廳點餐，下次學叫飲品"),
            speech("試吓叫個常餐吖。", "chat", "yue"),
        )
    )
    assert resp.ok and audio == [("試吓叫個常餐吖。", False)]
    assert t.info["intent"] == "chat" and t.info["live_tools"][0]["ok"]
    s.memory.remember(t, "ok", NOW)
    assert "學叫飲品" in fresh(cfg)._history_seed()
    assert s.memory.active(NOW)[0]["expires_at"] == "2026-02-15T21:45:00"
    cfg.live.memory.enabled = False
    assert not fresh(cfg)._history_seed()


@pytest.mark.parametrize(
    ("text", "params"),
    [
        ("我隻貓叫芒果", {}),
        ("唔好記住呢件事", {}),
        ("我唔想記住", {"scope": "short"}),
        ("幫我記住呢句點講？", {}),
        ("我想翻譯幫我記低", {}),
        ("請記住我隻貓叫芒果", {"spoken_language": "zh"}),
        ("記住我隻貓叫芒果", {"request_kind": "practice"}),
        ("記住我隻貓叫芒果", {"request_kind": "uncertain"}),
        ("記住我隻貓叫芒果", {"content": None}),
        ("幫我記低", {"content": "x" * 241}),
        ("幫我記住", {"content": ["x"]}),
        ("記住", {"op": "delete"}),
        ("你記唔記得我隻貓叫咩名呀", {"scope": "short"}),
        ("你记不记得我刚才讲过", {}),
        ("你好呀", {"scope": "short"}),
        ("記住", {"path": "/wrong"}),
        ("記住", {"id": "missing"}),
        ("記住", {"scope": "permanent"}),
        ("", {"scope": "short"}),
    ],
)
def test_unauthorized_or_invalid_memory_changes_do_not_write(cfg, text, params):
    s = fresh(cfg)
    event = call("memory_update", **{"op": "save", "content": "貓叫芒果", "scope": "long", **params})
    t = make_turn(info={"asr_text": text})
    result = asyncio.run(s._turn_tools(t).call(event))
    assert not result.result["ok"] and not s.memory.notes_path.exists()


@pytest.mark.parametrize("text", ["唔好忘記我隻貓", "上次講過啲咩", "我今日心情好好", "唔好刪除記憶"])
def test_forgetting_requires_an_explicit_current_request(cfg, text):
    s = fresh(cfg)
    note = s.memory.update(NOW, op="save", scope="long", explicit=True, content="貓叫芒果")
    event = call("memory_update", op="forget", id=note["id"])
    reply = asyncio.run(s._turn_tools(make_turn(info={"asr_text": text})).call(event))
    assert not reply.result["ok"] and len(s.memory.active(NOW)) == 1


def test_blocked_recall_write_can_be_followed_by_read_only_search(cfg):
    s = fresh(cfg)
    s.memory.remember(saved(), "ok", NOW)
    t, _, _ = asyncio.run(
        ask(
            s,
            *transcript("你记不记得我刚才讲过，屋企嗰只猫叫咩名啊？"),
            call("memory_update", op="save", scope="long"),
            call("history_search", "retry", query="貓"),
            speech("你隻貓叫芒果。", "chat", "yue"),
        )
    )
    denied, search, _ = [entry["result"] for entry in results(s)]
    assert "history_search" in denied["instruction"] and not denied["ok"] and search["matches"]
    assert t.info["live_blocked"] and not s.memory.notes_path.exists()


def test_imported_chat_cannot_supply_missing_arguments_or_change_a_device(cfg):
    async def run():
        session = fresh(cfg)
        speaker = session.responder.ctx.speaker = SimpleNamespace(volume=0.6)
        session.memory.remember(saved("五分鐘，音量較到八成。"), "ok", NOW)
        t, _, _ = await ask(session, *transcript("今日好開心"), call("volume_mute"))
        assert t.info["live_blocked"] and speaker.volume == 0.6
        t, _, _ = await ask(session, *transcript("我想較個計時器"), call(duration=300))
        assert t.info["ask"] == "duration" and not timers(session)
        await ask(session, *transcript("三分鐘"), call(duration=180))
        assert not timers(session)
        await approve(session)
        assert timers(session) == [180]
        t, _, _ = await ask(session, *transcript("音量幫我改一改"), call("volume_set", percent=80))
        assert t.info["ask"] == "percent" and speaker.volume == 0.6
        await ask(session, *transcript("三成"), call("volume_set", percent=30))
        assert speaker.volume == 0.6
        await approve(session)
        assert speaker.volume == 0.3
        t, _, _ = await ask(session, *transcript("今日好開心"), call("timer_cancel"))
        assert t.info["live_blocked"] and timers(session) == [180]

    asyncio.run(run())


def test_regex_checks_original_field_boundaries_and_escaped_json(cfg):
    m = LiveMemory(cfg)
    m.remember(saved("貓", "佢叫芒果"), "ok", NOW)
    m.remember(saved('佢叫"布甸"', "好名"), "ok", NOW)
    assert m.search(set(), NOW, pattern="^貓$")[0]["assistant"] == "佢叫芒果"
    assert m.search(set(), NOW, pattern='"布甸"')[0]["user"] == '佢叫"布甸"'
    assert not m.search(set(), NOW, pattern="貓.*芒果")
    assert not m.search(set(), NOW, pattern="assistant")


def test_failed_regex_can_retry_with_keywords_only_and_cannot_call_actions(cfg):
    s = fresh(cfg)
    s.memory.remember(saved(), "ok", NOW)
    asyncio.run(
        ask(
            s,
            *transcript("我隻貓叫咩名？"),
            call("history_search", query="(?=貓)", regex=True),
            call("timer_set", "no", duration=300),
            call("history_search", "retry", query="貓"),
            call("history_search", "again", query="貓"),
            speech("芒果", "chat", "yue"),
        )
    )
    bad, blocked, found, again, _ = [entry["result"] for entry in results(s)]
    assert not bad["ok"] and not blocked["ok"] and not again["ok"] and not timers(s)
    assert found["ok"] and "芒果" in found["matches"][0]["user"]


def test_full_long_memory_failure_is_spoken_locally(cfg):
    cfg.live.memory.long_chars = 4
    s = fresh(cfg)
    s.memory.update(NOW, op="save", content="隻貓芒果", scope="long", explicit=True)
    t, spoken, reply = asyncio.run(
        ask(
            s,
            *transcript("記住我鍾意飲奶茶"),
            call("memory_update", op="save", scope="long", content="飲奶茶"),
            speech("記住咗喇", "chat", "yue"),
        )
    )
    assert not reply.ok and not t.info["action_ok"] and "滿" in spoken[0][0] and len(spoken) == 1
    assert results(s)[0]["result"]["spoken"] and not results(s)[0]["result"]["ok"]
    assert [n["content"] for n in s.memory.active(NOW)] == ["隻貓芒果"]


def test_cancelled_during_note_update_does_not_write(cfg):
    t = make_turn()
    t.cancelled.set()
    m = LiveMemory(cfg)
    with pytest.raises(MemoryRequestError, match="cancelled"):
        m.update(NOW, op="save", content="唔應該寫入", scope="short", cancelled=t.cancelled)
    assert not m.notes_path.exists()


@pytest.mark.parametrize("native", [True, False])
def test_spoken_duration_question_only_arms_followup_in_current_session(cfg, native):
    async def run():
        s = fresh(cfg)
        question = "唔好意思，請問你想計幾耐呀？話畀我知就可以喇。"
        model = transcript(question, "model") if native else [speech(question, "clarify", "yue")]
        turn, audio, result = await ask(s, *transcript("帮我计时。"), *model)
        assert result.followup and turn.info["ask"] == "duration" and not timers(s)
        assert audio == [("要計幾耐呀？", False)]
        s.memory.remember(turn, "ok", NOW)
        assert s.memory.search(keywords("計時"), NOW)[0]["kind"] == "command"
        assert not fresh(cfg)._history_seed()
        await ask(s, *transcript("三分鐘"), call(duration=180))
        assert not timers(s)
        await approve(s)
        assert timers(s) == [180]

    asyncio.run(run())


def test_freeform_timer_question_is_not_imported_as_chat(cfg):
    s = fresh(cfg)
    question = "收到，咁你想設定幾多分鐘呀？"
    turn, _, _ = asyncio.run(ask(s, *transcript("我想倒數計時"), speech(question, "clarify", "yue")))
    assert turn.info["ask"] == "duration" and turn.info["reply_text"] == question
    s.memory.remember(turn, "ok", NOW)
    assert not fresh(cfg)._history_seed()


def test_declining_explicit_memory_edit_does_not_change_notes(cfg):
    async def run():
        a = fresh(cfg)
        note = a.memory.update(NOW, op="save", scope="long", content="我隻貓叫芒果", explicit=True)
        before = a.memory.notes_path.read_bytes()
        t, _, _ = await ask(
            a, *transcript("幫我忘記隻貓個名"), call("memory_update", op="forget", id=note["id"])
        )
        assert t.info["confirmation"] == "pending" and "芒果" not in t.info["reply_text"]
        assert note["id"] not in str(t.info) and a.memory.notes_path.read_bytes() == before
        t, _, _ = await ask(a, *transcript("唔使喇"), call("confirm_action", accept=False))
        assert t.info["confirmation"] == "declined" and a.memory.notes_path.read_bytes() == before

    asyncio.run(run())


def test_confirmation_does_not_erase_another_sessions_edit(cfg):
    async def run():
        a = fresh(cfg)
        note = a.memory.update(NOW, op="save", scope="long", content="隻貓叫芒果", explicit=True)
        await ask(a, *transcript("幫我忘記隻貓個名"), call("memory_update", op="forget", id=note["id"]))
        assert "芒果" not in str(results(a))
        fresh(cfg).memory.update(
            NOW, op="save", scope="long", content="隻貓叫布甸", note_id=note["id"], explicit=True
        )
        t, _, _ = await approve(a)
        assert t.info["action_ok"] is False and "布甸" in fresh(cfg)._history_seed()
        assert "芒果" not in str(t.info) and "布甸" not in str(results(a))

    asyncio.run(run())
