"""逐帧验证唤醒归属、ASR 预览截止点、Live 首包与本机成员录入。"""

import time
from collections import deque
from concurrent.futures import Future
from contextlib import contextmanager

import numpy as np
import pytest

from catman_io.asr import Transcript, create_recognizer
from catman_io.asr.remote import RemoteUnavailable
from catman_io.audio.frames import FRAME_SECONDS
from catman_io.config import Config
from catman_io.dialog import ReplyDone, State, Turn
from catman_io.pipeline import VoicePipeline
from catman_io.responder import build_responder
from catman_io.stream.memory import LiveMemory
from catman_io.stream.session import LiveSession, LiveWorker
from catman_io.tts.speaker import ListOutput, Speaker
from catman_io.voiceprint.profiles import Profiles
from catman_io.voiceprint.remote import Match
from catman_io.voiceprint.session import WakeSession
from catman_io.voiceprint.skill import Approval
from catman_io.wakeword import Detection
from tests.test_live import FakeSocket, speech, transcript
from tests.test_pipeline import CountingResponder, FakeTTS
from tests.test_remote_asr import endpoint as endpoint
from tests.test_remote_asr import frames, until
from tests.test_voiceprint_memory import A, B

WAKE = 31999


class Detector:
    last_scores = {}

    def __init__(self):
        self.stream_time = 0.0

    def process_with_vad(self, frame, vad, *, gate_threshold):
        self.stream_time += FRAME_SECONDS
        det = Detection("siu_maau_jan", 1.0, self.stream_time, time.time())
        return ([det] if frame[0] == WAKE else []), float(frame[0] > 0)


class Prints:
    def __init__(self, cfg):
        self.profiles = Profiles(cfg)
        self.queries = []
        self.clips = []
        self.samples = deque()
        self.closed = False

    def identify(self, audio):
        future = Future()
        self.queries.append((audio, future))
        return future

    def answer(self, member, index=-1):
        self.queries[index][1].set_result(Match(member, time.monotonic()))

    def sample(self, audio):
        self.clips.append(audio)
        result = Future()
        result.set_result(self.samples.popleft())
        return result

    def close(self):
        self.closed = True


class Asr:
    def __init__(self, *texts):
        self.texts = deque(texts)
        self.audio = []

    def transcribe(self, audio):
        self.audio.append(audio)
        return Transcript(self.texts.popleft(), language="yue")


@contextmanager
def running(cfg, asr=None, *, responder=None, socket=None, tts=None):
    cfg.voiceprint.enabled = True
    cfg.dialog.earcons = False
    cfg.dialog.followup_seconds = 8
    cfg.vad.followup_guard_ms = 0
    det = Detector()
    prints = Prints(cfg)
    responder = responder or build_responder(cfg)
    worker = LiveWorker(LiveSession(responder, socket)) if socket else None
    pipe = VoicePipeline(
        cfg,
        frames=[],
        detector=det,
        vad=None,
        speaker=Speaker(ListOutput()),
        responder=responder,
        clock=lambda: det.stream_time,
        asr=asr,
        tts=tts,
        voiceprints=prints,
        live=worker,
    )
    pipe._worker.start()
    try:
        yield pipe, prints
    finally:
        pipe._shutdown()
        assert prints.closed and not pipe._worker.is_alive()


def wake(pipe):
    frames(pipe, 0, 18)
    frames(pipe, WAKE)
    return pipe.dialog.turn


def said(pipe, value=9):
    frames(pipe, value, 5)
    frames(pipe, 0, 8)


def next_step(pipe):
    turn = pipe.dialog.turn
    assert turn
    until(lambda: any(isinstance(e, ReplyDone) for e in list(pipe.events.queue)))
    frames(pipe, 0)
    until(lambda: not pipe._worker_busy and pipe.jobs.empty())
    return turn


@pytest.mark.parametrize("resume", [False, True])
def test_adopted_preview_uses_arrival_not_vad_end_and_invalidated_preview_does_not_count(
    endpoint, tmp_path, resume
):
    cfg, model = endpoint
    cfg.data_dir = str(tmp_path)
    with running(cfg, create_recognizer(cfg), responder=CountingResponder()) as (pipe, prints):
        a = prints.profiles.save("小竹", [A] * 3)
        turn = wake(pipe)
        clip, _ = prints.queries[0]
        assert len(clip) == 18 * 1280 and clip[-1] == WAKE
        frames(pipe, 11, 5)
        frames(pipe, 0, 3)
        until(lambda: pipe.remote.current.ready)
        prints.answer(a)
        if resume:
            frames(pipe, 12, 5)
            frames(pipe, 0, 3)
            until(lambda: len(model.audio) == 2)
        frames(pipe, 0, 5)
        next_step(pipe)
        assert turn.wake_session.member == (a if resume else None)
        assert turn.info["remote_asr"]["reused"]
        assert len(prints.queries) == 1
        assert not any(WAKE in signal for signal in model.audio)
        assert turn.wake_audio is None
        assert np.array_equal(turn.audio, model.audio[-1])


def test_asr_never_waits_or_reassigns_a_guest_on_followup(tmp_path):
    cfg = Config(data_dir=str(tmp_path))
    cfg.live.memory.enabled = True
    with running(cfg, Asr("而家幾點", "今日幾號")) as (pipe, prints):
        a = prints.profiles.save("阿橙", [A] * 3)
        first = wake(pipe)
        said(pipe)
        next_step(pipe)
        assert first.info["intent"] == "time.now"
        assert not prints.queries[0][1].done()
        prints.answer(a)
        said(pipe)
        second = next_step(pipe)
        assert first.wake_session is second.wake_session and second.wake_session.member is None
        assert len(prints.queries) == 1 and not list(tmp_path.rglob("*.jsonl"))


def test_fresh_wake_while_listening_then_interrupt_and_manual_wake_are_isolated(tmp_path):
    cfg = Config(data_dir=str(tmp_path))
    cfg.live.memory.enabled = True
    with running(cfg, Asr("而家幾點", "幫我計五分鐘", "確認")) as (pipe, prints):
        a = prints.profiles.save("阿橙", [A] * 3)
        b = prints.profiles.save("小竹", [B] * 3)
        old = wake(pipe)
        frames(pipe, WAKE)
        current = pipe.dialog.turn
        assert old.cancelled.is_set() and current is not old
        prints.answer(b)
        prints.answer(a, 0)
        said(pipe)
        next_step(pipe)
        assert current.wake_session.member == b
        assert not LiveMemory(cfg, b).path.exists() and not LiveMemory(cfg, a).path.exists()
        said(pipe)
        followup = next_step(pipe)
        assert followup.wake_session is current.wake_session
        assert pipe.responder.confirmation and len(prints.queries) == 2
        pipe.responder.ctx.state["pending"] = {"old": True}
        pipe.wake_now()
        frames(pipe, 0)
        said(pipe)
        last = next_step(pipe)
        assert last.wake_session.member is None and len(prints.queries) == 2
        assert not pipe.responder.ctx.timers.pending() and not pipe.responder.confirmation
        assert "pending" not in pipe.responder.ctx.state and "last_reply" not in pipe.responder.ctx.state


def test_silent_wake_timeout_and_cancel_do_not_keep_identity(tmp_path):
    cfg = Config(data_dir=str(tmp_path))
    with running(cfg, Asr("而家幾點")) as (pipe, prints):
        a = prints.profiles.save("阿橙", [A] * 3)
        wake(pipe)
        frames(pipe, 0, 70)
        assert pipe.dialog.state == State.IDLE and pipe._wake is None
        prints.answer(a)
        wake(pipe)
        pipe.stop_speaking()
        frames(pipe, 0)
        assert pipe.dialog.state == State.IDLE and pipe._wake is None
        prints.answer(a)
        wake(pipe)
        prints.queries[-1][1].set_exception(OSError("offline"))
        said(pipe)
        assert next_step(pipe).wake_session.member is None


@pytest.mark.parametrize("early", [False, True])
def test_pure_live_resolves_before_first_packet_and_keeps_followup_owner(tmp_path, early):
    cfg = Config(data_dir=str(tmp_path))
    cfg.live.enabled = cfg.live.memory.enabled = True
    sock = FakeSocket()
    sock.events.extend([*transcript("你好"), speech("你好呀", "chat", "yue")])
    sock.events.extend([*transcript("繼續"), speech("好呀", "chat", "yue")])
    with running(cfg, socket=sock) as (pipe, prints):
        a = prints.profiles.save("阿橙", [A] * 3)
        first = wake(pipe)
        frames(pipe, 0, 5)
        assert not sock.created and not sock.inputs
        if early:
            prints.answer(a)
        frames(pipe, 5, 5)
        until(lambda: sock.inputs)
        if not early:
            prints.answer(a)
        frames(pipe, 0, 8)
        next_step(pipe)
        assert len(sock.created) == 1 and ("阿橙" in sock.created[0][0]) is early
        assert b"".join(sock.inputs) == first.audio.tobytes()
        assert WAKE not in first.audio and pipe.asr is None
        said(pipe)
        followup = next_step(pipe)
        assert followup.wake_session is first.wake_session
        assert followup.wake_session.member == (a if early else None)
        assert len(sock.created) == len(prints.queries) == 1
        assert LiveMemory(cfg, a).path.exists() is early


@pytest.mark.parametrize("reason", ["asr_unavailable", "rule_miss"])
@pytest.mark.parametrize("early", [False, True])
def test_handoff_sends_original_audio_with_pinned_context(tmp_path, monkeypatch, reason, early):
    cfg = Config(data_dir=str(tmp_path))
    cfg.asr.backend = "remote"
    cfg.asr.remote.live_on_miss = cfg.asr.remote.fallback_to_live = True
    cfg.live.memory.enabled = True
    sock = FakeSocket()
    monkeypatch.setattr("catman_io.stream.gemini.GeminiSocket", lambda cfg: sock)
    sock.events.extend([*transcript("講個故事"), speech("從前有隻貓", "chat", "yue")])

    class Failed:
        def result(self):
            raise RemoteUnavailable("offline")

        def stats(self):
            return {"model": "test"}

    with running(cfg, Asr("講個故事")) as (pipe, prints):
        a = prints.profiles.save("阿橙", [A] * 3)
        pending = Future()
        turn = make_pending_turn(pending)
        if early:
            pending.set_result(Match(a, time.monotonic()))
        pipe._do_transcribe(turn, Failed() if reason == "asr_unavailable" else None)
        if not early:
            pending.set_result(Match(a, time.monotonic()))
        assert turn.wake_session.resolve() == (a if early else None)
        assert ("阿橙" in sock.created[0][0]) is early
        assert turn.info["live_fallback"] == reason
        assert b"".join(sock.inputs) == turn.audio.tobytes()


def make_pending_turn(future):
    return Turn("test", 1, audio=np.arange(3000, dtype=np.int16), wake_session=WakeSession(future))


def setup_enrollment(pipe):
    first = wake(pipe)
    for _ in range(3):
        said(pipe)
        completed = next_step(pipe)
        assert completed.info["tier"] == "member"
        assert completed.audio is None and completed.wake_audio is None
        assert "asr_text" not in completed.info
    assert pipe.dialog.collecting and first.wake_session.management.stage == "sample"


def sample(pipe):
    frames(pipe, 0, 12)
    frames(pipe, 5, 6)
    assert pipe.dialog.state == State.FOLLOWUP
    frames(pipe, WAKE)
    assert pipe.dialog.state in (State.THINKING, State.SPEAKING)


def test_enrollment_only_three_detected_wakes_without_asr_or_live_or_journal(tmp_path, monkeypatch):
    from catman_io.cli import main

    cfg = Config(data_dir=str(tmp_path))
    cfg.asr.backend = "remote"
    cfg.asr.remote.live_on_miss = cfg.asr.remote.fallback_to_live = True
    cfg.live.memory.enabled = True
    asr = Asr("幫我登記聲紋", "我叫阿橙", "確認")
    tts = FakeTTS()
    with running(cfg, asr, tts=tts) as (pipe, prints):
        prints.samples.extend([A, B, A, A])
        setup_enrollment(pipe)
        assert any("阿橙" in text for text in tts.texts)
        assert not pipe.responder.confirmation
        for count in (1, 1, 2):
            sample(pipe)
            turn = next_step(pipe)
            assert turn.wake_audio is None and turn.audio is None
            assert len(turn.wake_session.management.samples) == count
            assert not prints.profiles.members()
        sample(pipe)
        pending = Approval(prints.profiles)
        until(pending.path.exists)
        assert not prints.profiles.members() and "template" not in pending.path.read_text()
        config = tmp_path / "device.yaml"
        config.write_text(f"data_dir: {tmp_path}\n")
        monkeypatch.setattr("builtins.input", lambda _: "确认")
        assert main(["member", "confirm", "-c", str(config)]) == 0
        final = next_step(pipe)
        assert final.wake_session.management is None and pipe.dialog.state == State.IDLE
        assert prints.profiles.match(A).name == "阿橙" and not pending.path.exists()
        assert len(prints.queries) == 1 and len(prints.clips) == 4
        assert len(asr.audio) == 3 and all(WAKE not in a for a in asr.audio)
        assert all(len(a) == 23040 and a[-1] == WAKE for a in prints.clips)
        assert pipe._fallback_live is None and not list(tmp_path.rglob("*.jsonl"))


@pytest.mark.parametrize("reason", ["no_voice", "cancel", "timeout", "manual", "rejected"])
def test_registration_expired_interrupted_or_denied_never_commits(tmp_path, reason):
    cfg = Config(data_dir=str(tmp_path))
    with running(cfg, Asr("登記聲紋", "小竹", "確認")) as (pipe, prints):
        setup_enrollment(pipe)
        if reason == "no_voice":
            prints.samples.append(None)
            sample(pipe)
            next_step(pipe)
        elif reason == "cancel":
            pipe.stop_speaking()
            frames(pipe, 0)
        elif reason == "timeout":
            frames(pipe, 0, 130)
        elif reason == "manual":
            pipe.wake_now()
            frames(pipe, 0)
            assert not pipe.dialog.collecting and pipe._wake.management is None
        else:
            prints.samples.extend([A] * 3)
            for i in range(3):
                sample(pipe)
                if i < 2:
                    next_step(pipe)
            pending = Approval(prints.profiles)
            until(pending.path.exists)
            pending.confirm(lambda _: False)
            next_step(pipe)
        if reason != "manual":
            assert pipe.dialog.state == State.IDLE
        assert not prints.profiles.members() and not list(tmp_path.rglob("*.json*"))


@pytest.mark.parametrize("operation", ["更改登記稱呼", "重新錄過聲紋", "刪除登記資料"])
def test_existing_member_only_mutates_with_both_confirmations(tmp_path, operation):
    cfg = Config(data_dir=str(tmp_path))
    answers = [operation] + (["阿貓"] if operation.startswith("更改") else []) + ["確認"]
    with running(cfg, Asr(*answers)) as (pipe, prints):
        owner = prints.profiles.save("小竹", [A] * 3)
        wake(pipe)
        prints.answer(owner)
        for _ in answers[:-1]:
            said(pipe)
            next_step(pipe)
        said(pipe)
        if operation.startswith("重新"):
            next_step(pipe)
            prints.samples.extend([B] * 3)
            for i in range(3):
                sample(pipe)
                if i < 2:
                    next_step(pipe)
        pending = Approval(prints.profiles)
        until(pending.path.exists)
        assert prints.profiles.match(A) == owner
        pending.confirm(lambda message: owner.name in message)
        next_step(pipe)
        if operation.startswith("刪除"):
            assert not prints.profiles.members()
        elif operation.startswith("重新"):
            assert prints.profiles.match(B).key == owner.key and not prints.profiles.match(A)
        else:
            assert prints.profiles.match(A).name == "阿貓"


def test_management_asr_failure_never_hands_over_name_to_live(tmp_path):
    cfg = Config(data_dir=str(tmp_path))
    cfg.asr.backend = "remote"
    cfg.asr.remote.fallback_to_live = True

    class Failure:
        def result(self):
            raise RemoteUnavailable("offline")

        def stats(self):
            return {"model": "test"}

    with running(cfg, Asr("登記聲紋")) as (pipe, prints):
        turn = wake(pipe)
        said(pipe)
        next_step(pipe)
        answer = Turn("next", 2, followup=True, wake_session=turn.wake_session, audio=np.zeros(3000))
        pipe._do_transcribe(answer, Failure())
        assert answer.info["tier"] == "member" and not answer.info.get("live_fallback")
        assert pipe._fallback_live is None and not prints.profiles.members()


def test_identity_query_keeps_conversation_and_does_not_require_live(tmp_path):
    with running(Config(data_dir=str(tmp_path)), Asr("你知唔知我係邊個", "而家幾點")) as (pipe, prints):
        member = prints.profiles.save("阿橙", [A] * 3)
        wake(pipe)
        prints.answer(member)
        said(pipe)
        who = next_step(pipe)
        assert "阿橙" in who.info["reply_text"] and not who.wake_session.management
        said(pipe)
        assert next_step(pipe).wake_session is who.wake_session
        assert len(prints.queries) == 1 and not pipe._fallback_live


def test_stop_while_terminal_prompt_invalidates_request(tmp_path):
    with running(Config(data_dir=str(tmp_path)), Asr("刪除登記資料", "確認")) as (pipe, prints):
        member = prints.profiles.save("阿橙", [A] * 3)
        wake(pipe)
        prints.answer(member)
        said(pipe)
        next_step(pipe)
        said(pipe)
        pending = Approval(prints.profiles)
        until(pending.path.exists)
        pipe.stop_speaking()
        frames(pipe, 0)
        until(lambda: not pending.path.exists())
        with pytest.raises(ValueError):
            pending.confirm(lambda _: True)
        assert prints.profiles.match(A) == member
