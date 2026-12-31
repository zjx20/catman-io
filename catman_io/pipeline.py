"""语音流水线：采集 → 唤醒 → 端点 → 识别 → 应答（意图 / 动作 / 大脑）→ 合成 → 播放。

线程：
- 主线程跑帧循环：每帧过唤醒检测与 VAD，喂给 :class:`~catman_io.dialog.Dialog`，执行它吐出的命令；
  其他线程的事件从一个队列里排空后再喂状态机，所以状态机只有主线程碰。
- worker 线程做慢活：识别、应答、合成，通过队列收活、通过事件队列汇报（开口了 / 播完了 / 失败）。
- Speaker 自带写线程。

``--wav`` 模式用文件代替麦克风：时钟是"喂了多少帧"（每帧 80 ms），在 IDLE / LISTENING /
FOLLOWUP 时尽快喂，在等 worker（THINKING / SPEAKING）时按真实节奏喂，这样超时之类的时间逻辑仍然成立。
"""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from catman_io.asr import SpeechRecognizer, Transcript
from catman_io.asr.remote import RemoteError, RemoteRecognizer, RemoteStream, RemoteUnavailable
from catman_io.audio.frames import FRAME_SAMPLES, FRAME_SECONDS, iter_frames, read_wav
from catman_io.config import Config
from catman_io.dialog import (
    Beep,
    Cancel,
    CollectSample,
    Deliver,
    Dialog,
    Event,
    LiveStarted,
    ReplyDone,
    ReplyStarted,
    StartTurn,
    State,
    StopSpeaking,
    TimerFired,
    Transcribe,
    TranscriptEmpty,
    Turn,
    TurnEnded,
    TurnFailed,
)
from catman_io.tts import StreamingSynthesizer, Synthesizer, clean_for_speech, split_sentences
from catman_io.tts.earcons import earcon, unavailable_audio
from catman_io.tts.speaker import Speaker
from catman_io.vad import SileroVAD
from catman_io.voiceprint.session import WakeSession
from catman_io.wakeword import Detection, WakeWordDetector

if TYPE_CHECKING:
    from catman_io.stream.session import LiveWorker
    from catman_io.voiceprint.remote import SpeakerClient
    from catman_io.voiceprint.skill import Step

log = logging.getLogger(__name__)
_prewarm_lock = threading.Lock()

ERROR_PHRASE = "唔好意思，出咗啲問題。"


@dataclass
class Response:
    """应答器一回合的结果（写日志用）。"""

    ok: bool = True
    error: str | None = None
    followup: bool = False
    info: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LiveHandoff:
    """规则层尚未播报或执行动作，交给 Live 听这句原声。"""

    reason: str


class ClockRef:
    """可以事后换掉的钟：部件先拿着它，pipeline 建好后再决定是墙钟还是音频时钟。"""

    def __init__(self, fn: Callable[[], float] = time.monotonic):
        self.fn = fn

    def __call__(self) -> float:
        return self.fn()


class Responder(Protocol):
    """听清一句话之后该做什么。说话通过 ``speak(text)`` 回调（可多次，按句播）。"""

    def respond(
        self, turn: Turn, transcript: Transcript, speak: Callable[[str], bool]
    ) -> Response | LiveHandoff: ...

    def deliver(self, turn: Turn, speak: Callable[[str], bool]) -> Response:
        """定时器到点之类的主动播报。"""

    def cancel(self) -> None: ...


class EchoResponder:
    """骨架用：把听到的复述一遍。"""

    def respond(self, turn: Turn, transcript: Transcript, speak: Callable[[str], bool]) -> Response:
        speak(f"你話：{transcript.text}")
        return Response(info={"intent": "echo"})

    def deliver(self, turn: Turn, speak: Callable[[str], bool]) -> Response:
        speak(str(turn.payload.get("say", "時間到喇")) if isinstance(turn.payload, dict) else "時間到喇")
        return Response()

    def cancel(self) -> None:
        pass


class WavFrames:
    """用 WAV 文件代替麦克风：切帧，末尾补几秒静音让端点器收口，之后一直给静音直到调用方停。"""

    def __init__(self, path: str | Path, *, channel: int = 0, tail_seconds: float = 3.0):
        self.path, self.channel, self.tail_seconds = Path(path), channel, tail_seconds
        self.exhausted = False

    def __iter__(self) -> Iterator[np.ndarray]:
        audio = read_wav(self.path, channel=self.channel)
        tail = np.zeros(int(self.tail_seconds * 16000), dtype=np.int16)
        yield from iter_frames(np.concatenate([audio, tail]))
        self.exhausted = True
        while True:
            yield np.zeros(FRAME_SAMPLES, dtype=np.int16)


class VoicePipeline:
    def __init__(
        self,
        cfg: Config,
        *,
        frames: Any,
        detector: WakeWordDetector,
        vad: SileroVAD,
        speaker: Speaker,
        responder: Responder,
        asr: SpeechRecognizer | None = None,
        tts: Synthesizer | None = None,
        clock: Callable[[], float] | None = None,
        on_turn: Callable[[Turn, str], None] | None = None,
        on_status: Callable[[str], None] | None = None,
        stop_source: Callable[[], None] | None = None,
        realtime: bool = False,
        max_seconds: float | None = None,
        timers: Any = None,
        clock_ref: ClockRef | None = None,
        api: Any = None,
        live: LiveWorker | None = None,
        voiceprints: SpeakerClient | None = None,
    ):
        self.cfg = cfg
        self.frames = frames
        self.detector = detector
        self.vad = vad
        self.speaker = speaker
        self.responder = responder
        self.asr = asr
        self.remote = asr if isinstance(asr, RemoteRecognizer) and live is None else None
        self.tts = tts
        self.streaming_tts = tts if isinstance(tts, StreamingSynthesizer) else None
        self.on_turn = on_turn
        self.on_status = on_status
        self.stop_source = stop_source
        self.realtime = realtime
        self.max_seconds = max_seconds
        self.live = live
        self.voiceprints = voiceprints
        self._wake: WakeSession | None = None
        self._deferred_live: Turn | None = None
        # 仅在确认要交给 Live 时创建连接。跟进窗口由帧线程管理。
        self._fallback_live: LiveWorker | None = None
        self._continue_live = False
        self.on_live_caption: Callable[[Turn, str, str], None] | None = None
        if self.remote and cfg.live_fallback_enabled:
            self.remote.retry_http = False
        self.dialog = Dialog(
            cfg.dialog, cfg.vad, live=cfg.live if live else None, split_wakes=cfg.voiceprint.enabled
        )
        self.file_mode = isinstance(frames, WavFrames)
        self.frames_seen = 0
        self.clock = clock or (self._audio_clock if self.file_mode else time.monotonic)
        if clock_ref is not None:
            clock_ref.fn = self.clock
        self.speaker.clock = self.clock  # 首包时间要和对话时间戳用同一个钟
        if hasattr(self.responder, "clock"):
            self.responder.clock = self.clock
        self.timers = timers
        self.api = api  # ApiServer，run() 时启动、结束时停
        self.events: queue.Queue[Event] = queue.Queue()
        self.jobs: queue.Queue[tuple[str, Turn | None, Any] | None] = queue.Queue()
        ring_frames = max(1, int(cfg.dialog.wake_context_seconds / FRAME_SECONDS))
        if cfg.voiceprint.enabled:
            # 声纹只取唤醒词附近的短窗口，不随训练录音配置延长，也不留存唤醒原声。
            ring_frames = int(1.5 / FRAME_SECONDS)
        self._ring: deque[np.ndarray] = deque(maxlen=ring_frames)
        self._stop = threading.Event()
        self._worker_busy = False
        self._force_wake = False
        self._stop_speaking = threading.Event()
        # 最近一帧的状态 / 唤醒分数 / 人声概率，给网页 demo 之类的旁观者看（每帧整体替换，读的一方不用加锁）
        self.meter: dict[str, Any] = {"state": self.dialog.state.value, "wake": 0.0, "vad": 0.0}
        self._worker = threading.Thread(target=self._worker_loop, name="responder", daemon=True)
        self.last_text = ""
        self.turns_done = 0

    # ---- 对外 ----

    def stop(self) -> None:
        self._stop.set()
        if self.stop_source is not None:
            self.stop_source()

    def wake_now(self) -> None:
        """下一帧当作听到了唤醒词（按钮唤醒 / 测试用）；可以从别的线程调。"""
        self._force_wake = True

    def stop_speaking(self) -> None:
        self._stop_speaking.set()
        self.speaker.stop()

    def status(self) -> dict[str, Any]:
        return {
            "state": self.dialog.state.value,
            "turns": self.turns_done,
            "last_text": self.last_text,
            "frames": self.frames_seen,
            "dropped": getattr(self.frames, "dropped", None),
        }

    def run(self) -> None:
        self._worker.start()
        try:
            if self.remote:
                self.remote.start()
            if self.streaming_tts:
                self.streaming_tts.start()
            if self.voiceprints:
                self.voiceprints.start()
            if self.api is not None:
                self.api.start()
            for frame in self.frames:
                if self._stop.is_set():
                    break
                self.frames_seen += 1
                self._step(frame)
                if self._should_end():
                    break
        finally:
            self._shutdown()

    # ---- 主线程 ----

    def _audio_clock(self) -> float:
        return self.frames_seen * FRAME_SECONDS

    def _step(self, frame: np.ndarray) -> None:
        t_frame = time.perf_counter()
        now = self.clock()
        self._ring.append(frame)
        gate = self.cfg.wakeword.gate_threshold if self.dialog.state == State.IDLE else 0.0
        dets, prob = self.detector.process_with_vad(frame, self.vad, gate_threshold=gate)
        if self._force_wake:
            self._force_wake = False
            if not dets:
                dets = [Detection("manual", 1.0, self.detector.stream_time, time.time())]
        cmds = []
        previous_state = self.dialog.state
        if self._stop_speaking.is_set():
            self._stop_speaking.clear()
            cmds += self.dialog.stop(now)
        if self.timers is not None:
            for t in self.timers.poll(now):
                self.events.put(TimerFired(t))
        while True:
            try:
                ev = self.events.get_nowait()
            except queue.Empty:
                break
            cmds += self.dialog.on_event(now, ev)
        cmds += self.dialog.on_frame(now, frame, dets, prob)
        for cmd in cmds:
            self._execute(cmd, now)
        if self.dialog.state == State.IDLE and self._wake:
            self._end_wake()
        if previous_state == State.FOLLOWUP and self.dialog.state == State.IDLE:
            # 追问超时或按了停止，及时丢掉待确认的请求。Live 自己在 park / close 时清理。
            if getattr(self.responder, "confirmation", None) is not None:
                self.responder.cancel()
        if self._continue_live and (
            dets or self.dialog.state == State.IDLE or (self.dialog.turn and self.dialog.turn.kind != "voice")
        ):
            # 新唤醒、窗口结束或闹铃都结束接管。下一句重新尝试 VPS。
            self._continue_live = False
            self.dialog.live = None
            self.jobs.put(("end_fallback", None, None))
        if self.live or self._continue_live:
            if self.dialog.state == State.LISTENING and self.dialog.turn:
                audio = self.dialog.endpointer.take_audio()
                if audio is not None:
                    self._start_deferred_live(self.dialog.turn)
                    self.jobs.put(("live", self.dialog.turn, audio))
            elif self.dialog.state == State.IDLE and previous_state != State.IDLE:
                if self.cfg.voiceprint.enabled:
                    self.jobs.put(("disconnect", None, True))
                else:
                    self.jobs.put(("park", None, None))
        elif self.remote and self.dialog.state == State.LISTENING:
            self.remote.feed(self.dialog.endpointer)
        score = max(self.detector.last_scores.values()) if self.detector.last_scores else 0.0
        self.meter = {"state": self.dialog.state.value, "wake": score, "vad": prob}
        if self.on_status is not None:
            self.on_status(f"{self.dialog.state.value:<9} wake={score:4.2f} vad={prob:4.2f} {self.last_text}")
        waiting = self.dialog.state in (State.THINKING, State.SPEAKING)
        if self.realtime or (self.file_mode and waiting):
            time.sleep(max(0.0, FRAME_SECONDS - (time.perf_counter() - t_frame)))

    def _end_wake(self) -> None:
        if self._wake:
            self._wake.end()
        self._wake = self._deferred_live = None

    def _start_deferred_live(self, turn: Turn) -> None:
        # 纯 Live 没有 ASR 截止点。在首包可发送的这一帧决定，不能因为 worker 积压多等。
        if self._deferred_live is turn:
            self._deferred_live = None
            assert turn.wake_session is not None
            turn.wake_session.resolve()
            self.jobs.put(("live", turn, None))

    def _execute(self, cmd: Any, now: float) -> None:
        if isinstance(cmd, Beep):
            if cmd.kind == "wake" and self.cfg.voiceprint.enabled:
                self._end_wake()
                turn = self.dialog.turn
                pending = None
                if turn and turn.wake_model != "manual" and self.voiceprints and self._ring:
                    try:
                        pending = self.voiceprints.identify(np.concatenate(self._ring))
                    except Exception as exc:
                        log.warning("speaker lookup skipped (%s)", type(exc).__name__)
                self._wake = WakeSession(pending)
                self.last_text = ""
                self.jobs.put(("new_session", None, None))
            if self.cfg.dialog.earcons:
                self.speaker.say(earcon(cmd.kind), gen=None)
        elif isinstance(cmd, StartTurn):
            self.speaker.set_gen(cmd.turn.gen)
            if self.cfg.voiceprint.enabled:
                if cmd.turn.kind != "voice":
                    self._end_wake()
                    self.jobs.put(("new_session", None, None))
                cmd.turn.wake_session = self._wake
                if self._wake and self._wake.management:
                    # 即使在姓名转写返回前被打断，也不能把管理录音落进训练日志。
                    cmd.turn.info["tier"] = "member"
            elif self._ring:
                cmd.turn.wake_audio = np.concatenate(list(self._ring))
            log.info("turn %s start (gen %d, followup=%s)", cmd.turn.id, cmd.turn.gen, cmd.turn.followup)
            # 新唤醒也可能恰好打断了播报。只有免唤醒的跟进和插话才沿用 Live。
            if self._continue_live and cmd.turn.t_wake is None and cmd.turn.kind == "voice":
                cmd.turn.info["live_fallback"] = "barge_in" if cmd.turn.barge_in else "followup"
            if cmd.turn.kind == "voice" and (self.live or cmd.turn.info.get("live_fallback")):
                if self.live and cmd.turn.wake_session and cmd.turn.t_wake is not None:
                    self._deferred_live = cmd.turn
                else:
                    self.jobs.put(("live", cmd.turn, None))
        elif isinstance(cmd, CollectSample):
            self.jobs.put(("sample", cmd.turn, np.concatenate(self._ring)))
            self._ring.clear()
        elif isinstance(cmd, Transcribe):
            self._start_deferred_live(cmd.turn)
            # 固定这一句的结果。即使 worker 稍后才取任务，也不会读到下一回合的转写。
            stream = None
            if self.remote and not self._continue_live and cmd.turn.audio is not None:
                stream = self.remote.seal(cmd.turn.audio)
            self.jobs.put(("transcribe", cmd.turn, stream))
        elif isinstance(cmd, Cancel):
            cmd.turn.cancelled.set()
            if self.remote:
                self.remote.cancel()
            self.speaker.set_gen(None)
            if self.live:
                self.live.cancel(cmd.turn)
                if not (self.dialog.turn and self.dialog.turn.barge_in):
                    self.jobs.put(("disconnect", None, True))
            if self._fallback_live:
                self._fallback_live.cancel(cmd.turn)
            self.responder.cancel()
            self.speaker.stop()
            if self.streaming_tts:
                self.streaming_tts.cancel()
        elif isinstance(cmd, StopSpeaking):
            self.speaker.stop()
        elif isinstance(cmd, TurnEnded):
            if self.dialog.collecting:
                self._ring.clear()  # 录入样本不含上一条提示音
            if self.remote:
                self.remote.cancel()
            self.jobs.put(("finish", cmd.turn, cmd.status))
            if cmd.turn.info.get("live_fallback"):
                self._continue_live = True
                if not self.dialog.live:
                    # 只授权故障切换时仍只接受免唤醒跟进，不额外开启播报中的拾音。
                    self.dialog.live = replace(self.cfg.live, barge_in=False)
        elif isinstance(cmd, Deliver):
            self.jobs.put(("deliver", cmd.turn, None))

    def _should_end(self) -> bool:
        if self.max_seconds is not None and self.frames_seen * FRAME_SECONDS >= self.max_seconds:
            return True
        if self.file_mode and self.frames.exhausted and self.dialog.state == State.IDLE:
            return self.jobs.empty() and not self._worker_busy
        return False

    def _shutdown(self) -> None:
        self._stop.set()
        if self.stop_source is not None:
            self.stop_source()
        if self.dialog.turn is not None:
            self.dialog.turn.cancelled.set()
            live = self.live or self._fallback_live
            if live:
                live.cancel(self.dialog.turn)
                self.speaker.set_gen(None)
                self.speaker.stop()
        if self.remote:
            self.remote.close()
        if self.streaming_tts:
            self.streaming_tts.close()
        if self.voiceprints:
            self.voiceprints.close()
        self._end_wake()
        self.jobs.put(None)
        self._worker.join(timeout=5.0)
        self.speaker.wait(timeout=2.0)
        self.speaker.close()
        if self.api is not None:
            self.api.stop()

    # ---- worker 线程 ----

    def _worker_loop(self) -> None:
        park = False
        while True:
            job = self.live.wait_for_job(self.jobs.get) if park and self.live else self.jobs.get()
            park = False
            if job is None:
                live = self.live or self._fallback_live
                if live:
                    live.close(shutdown=True)
                return
            kind, turn, arg = job
            self._worker_busy = True
            try:
                if kind == "new_session":
                    # 排在旧 worker 任务之后，避免原应答器迟写的状态进入新会话。
                    self.responder.cancel()
                    if hasattr(self.responder, "ctx"):
                        self.responder.ctx.state.pop("pending", None)
                        self.responder.ctx.state.pop("last_reply", None)
                    brain = getattr(self.responder, "brain", None)
                    if hasattr(brain, "forget"):
                        brain.forget("voice")
                    if self.live:
                        self.live.close(abort=True)
                    continue
                if kind == "park":
                    park = True
                    continue
                if kind == "disconnect" and self.live:
                    self.live.close(abort=arg)
                    continue
                if kind == "end_fallback":
                    if self._fallback_live:
                        self._fallback_live.close(abort=True)
                    continue
                assert turn is not None
                if kind == "live":
                    live = self.live or self._fallback_live
                    assert live is not None
                    session = live.session
                    if (
                        arg is not None
                        and self.cfg.live.prewarm_clock
                        and not session.sent
                        and not session.failed
                        and not turn.cancelled.is_set()
                        and hasattr(self.tts, "prepare_clock")
                    ):
                        from catman_io.actions.builtin import time_reply

                        self.tts.prepare_clock(time_reply(session.responder.ctx.now()))
                    live.feed(turn, arg)
                elif kind == "transcribe":
                    self._do_transcribe(turn, arg)
                elif kind == "sample":
                    self._member_sample(turn, arg)
                elif kind == "deliver":
                    self._do_deliver(turn)
                elif kind == "finish":
                    self._do_finish(turn, arg)
            except Exception:  # noqa: BLE001
                log.exception("worker job %s failed for turn %s", kind, turn.id if turn else "-")
                if turn is not None and kind != "finish":
                    self.events.put(TurnFailed(turn.id, "worker error"))
            finally:
                self._worker_busy = not self.jobs.empty()

    def _speak_for(self, turn: Turn) -> Callable[[str], bool]:
        def speak(text: str) -> bool:
            spoke = False

            def play(pcm: np.ndarray) -> None:
                nonlocal spoke
                if turn.cancelled.is_set() or not self.speaker.say(pcm, gen=turn.gen):
                    raise asyncio.CancelledError
                if not spoke:
                    self.events.put(ReplyStarted(turn.id))
                    spoke = True

            for sentence in split_sentences(clean_for_speech(text)):
                if turn.cancelled.is_set() or turn.info.get("tts_failed"):
                    break
                turn.info.setdefault("reply_text", "")
                if self.tts is None:
                    if turn.info.get("tier") != "member":
                        log.info("(no tts) %s", sentence)
                    turn.info["reply_text"] += sentence
                    if not spoke:
                        self.events.put(ReplyStarted(turn.id))
                    spoke = True
                    continue
                t0 = time.perf_counter()
                try:
                    if self.streaming_tts:
                        self.streaming_tts.synthesize(sentence, on_audio=play, cancelled=turn.cancelled)
                    elif turn.info.get("tier") == "member" and hasattr(self.tts, "synthesize_async"):
                        play(asyncio.run(self.tts.synthesize_async(sentence, cache=False)))
                    else:
                        play(self.tts.synthesize(sentence))
                except asyncio.CancelledError:
                    break
                except RemoteError as exc:
                    if not turn.cancelled.is_set():
                        log.warning("turn %s: %s", turn.id, exc)
                        # 动作可能已经完成。播报失败不重新进入应答器，也不重播半句。
                        turn.info.update(tts_failed=True, error=str(exc))
                    break
                finally:
                    turn.info["tts_seconds"] = turn.info.get("tts_seconds", 0.0) + time.perf_counter() - t0
                turn.info["reply_text"] += sentence
            return spoke

        return speak

    def _do_transcribe(self, turn: Turn, stream: RemoteStream | None = None) -> None:
        if turn.cancelled.is_set() or turn.audio is None:
            return
        if self.live or turn.info.get("live_fallback"):
            live = self.live or self._fallback_live
            assert live is not None
            self._respond(turn, lambda _: live.respond(turn, partial(self._speak_live, turn)))
            self.last_text = turn.info.get("asr_text", "")
            return
        t0 = time.perf_counter()
        wake = turn.wake_session
        if stream is not None:
            try:
                transcript = stream.result()
                arrived = getattr(stream, "received_at", None)
            except RemoteError as exc:
                if turn.cancelled.is_set():
                    return
                if wake:
                    wake.resolve()
                self.responder.cancel()  # 不能让确认跨过识别失败或故障切换
                log.warning("turn %s: %s", turn.id, exc)
                turn.info["remote_asr"] = {
                    **stream.stats(),
                    "error": str(exc),
                    "wait_ms": round((time.perf_counter() - t0) * 1000),
                }
                if wake and wake.management:
                    # 姓名、确认等管理步骤不能在识别失败时转交 Live。
                    self._member_failed(turn)
                elif self.cfg.live_fallback_enabled and isinstance(exc, RemoteUnavailable):
                    self._respond(turn, lambda _: self._handoff(turn, "asr_unavailable"))
                else:
                    turn.info["error"] = str(exc)
                    self.events.put(TurnFailed(turn.id, str(exc)))
                return
        else:
            transcript = self.asr.transcribe(turn.audio) if self.asr is not None else Transcript("")
            arrived = time.monotonic()
        if turn.cancelled.is_set():
            return
        if wake:
            wake.resolve(arrived)
        if stream is not None:
            turn.info["remote_asr"] = stream.stats(transcript)
        turn.info["asr_seconds"] = time.perf_counter() - t0
        turn.info["t_asr_done"] = self.clock()
        if wake and self._member_command(turn, transcript):
            return
        turn.info["asr_text"] = transcript.text
        turn.info["asr_lang"] = transcript.language
        self.last_text = transcript.text
        log.info("turn %s asr %.2fs: %r", turn.id, turn.info["asr_seconds"], transcript.text)
        if turn.cancelled.is_set():
            return
        if not transcript.text.strip():
            self.events.put(TranscriptEmpty(turn.id))
            return

        def respond(speak: Callable[[str], bool]) -> Response:
            result = self.responder.respond(turn, transcript, speak)
            if isinstance(result, LiveHandoff):
                if not self.cfg.hybrid_enabled:
                    return Response(ok=False, error="Live handoff disabled")
                return self._handoff(turn, result.reason)
            return result

        self._respond(turn, respond)

    def _member_command(self, turn: Turn, transcript: Transcript) -> bool:
        """只从本机识别路径进入。管理状态不放进通用补槽、确认或模型工具。"""
        from catman_io.voiceprint.skill import CANCELLED, MemberSkill, Step, command

        wake = turn.wake_session
        assert wake
        skill = wake.management
        if skill is None:
            operation = command(transcript.text)
            if not operation:
                return False
            if (
                self.cfg.asr.backend == "remote"
                and (self.cfg.asr.remote.require_cantonese or self.cfg.hybrid_enabled)
                and transcript.language != "yue"
            ):
                self._member_reply(turn, Step("管理聲紋請用廣東話再講一次吖。"))
                return True
            self.responder.cancel()
            if hasattr(self.responder, "ctx"):
                self.responder.ctx.state.pop("pending", None)
            if operation in ("register", "record") and not self.voiceprints:
                self._member_failed(turn)
                return True
            skill = wake.management = MemberSkill(operation, wake.member)
        if turn.forced_end or not transcript.text.strip():
            self._member_reply(turn, Step(CANCELLED))
        else:
            self._member_reply(turn, skill.hear(transcript.text))
        return True

    def _member_sample(self, turn: Turn, audio: np.ndarray) -> None:
        if turn.cancelled.is_set():
            return
        wake = turn.wake_session
        skill = wake.management if wake else None
        if not self.voiceprints or not skill:
            self._member_failed(turn)
            return
        try:
            pending = self.voiceprints.sample(audio)
            deadline = time.monotonic() + self.cfg.voiceprint.timeout * 2 + 0.5
            while not pending.done():
                if turn.cancelled.wait(0.02):
                    return
                if time.monotonic() >= deadline:
                    raise TimeoutError
            step = skill.sample(self.voiceprints.profiles, pending.result())
        except Exception as exc:
            log.warning("speaker enrollment failed (%s)", type(exc).__name__)
            self._member_failed(turn)
            return
        self._member_reply(turn, step)

    def _member_failed(self, turn: Turn) -> None:
        from catman_io.voiceprint.skill import FAILED, Step

        self._member_reply(turn, Step(FAILED))

    def _member_reply(self, turn: Turn, step: Step) -> None:
        from catman_io.voiceprint.profiles import Profiles
        from catman_io.voiceprint.skill import CANCELLED, FAILED, Approval

        wake = turn.wake_session
        assert wake
        skill = wake.management
        turn.info.update(tier="member", intent="member", member_step=step.next)
        if skill and skill.operation == "who":
            turn.info["intent"] = "member.who"
        turn.audio = None
        self.last_text = ""

        def respond(speak: Callable[[str], bool]) -> Response:
            played = speak(step.text)
            if step.next == "approval" and skill:
                if not played or not self._prompt_played(turn, self.speaker.wait(timeout=30)):
                    return Response(ok=False, error="member prompt not delivered")
                profiles = Profiles(self.cfg)
                try:
                    approved = Approval(profiles).wait(skill.description(), turn.cancelled)
                    if not turn.cancelled.is_set():
                        speak(skill.apply(profiles) if approved else CANCELLED)
                except (OSError, ValueError, TypeError, KeyError) as exc:
                    log.warning("member change failed (%s)", type(exc).__name__)
                    speak(FAILED)
            return Response(followup=step.next in ("name", "confirm", "sample"))

        try:
            self._respond(turn, respond)
        finally:
            if step.next in ("", "approval") or turn.cancelled.is_set() or turn.info.get("tts_failed"):
                wake.management = None

    def _handoff(self, turn: Turn, reason: str) -> Response:
        """只接管尚未执行任何意图的整句。连接、工具和应答仍交给同一个 LiveWorker。"""
        if turn.cancelled.is_set() or turn.audio is None:
            return Response(ok=False)
        # 只保留识别耗时和语种供排查。Live 输入转写必须从空串开始，避免拼入 SenseVoice 文本。
        stats = turn.info.get("remote_asr")
        if stats and "error" not in stats and "asr_seconds" in turn.info:
            stats.update(wait_ms=round(turn.info["asr_seconds"] * 1000), language=turn.info.get("asr_lang"))
        for key in ("asr_text", "asr_lang", "asr_seconds", "t_asr_done"):
            turn.info.pop(key, None)
        turn.info.update(live_fallback=reason, live_model=self.cfg.live.model, tier="live")
        log.info("turn %s: switching to Live (%s)", turn.id, reason)
        try:
            # 不能让旧的规则追问在 Live 结束后误用下一句的参数。
            self.responder.ctx.state.pop("pending", None)
            if self._fallback_live is None:
                from catman_io.stream.gemini import GeminiSocket
                from catman_io.stream.session import LiveSession, LiveWorker

                session = LiveSession(self.responder, GeminiSocket(self.cfg.live))
                session.on_caption = self.on_live_caption
                self._fallback_live = LiveWorker(session)
            if self.cfg.hybrid_enabled:
                self.events.put(LiveStarted(turn.id, self.cfg.live))
            self._fallback_live.feed(turn, None)
            return self._fallback_live.respond(turn, partial(self._speak_live, turn))
        except Exception as exc:
            # 包括密钥缺失和初始化失败。异常可能含有敏感的代理或请求参数。
            log.warning("turn %s: Live handoff failed (%s)", turn.id, type(exc).__name__)
            turn.info["route_flags"] = ["llm_error"]
            return Response(ok=False, error=f"Live handoff failed ({type(exc).__name__})")
        finally:
            if not turn.cancelled.is_set():
                self.last_text = turn.info.get("asr_text", "")

    def _play_unavailable(self, turn: Turn) -> None:
        from catman_io.stream.session import UNAVAILABLE

        # 已经执行过动作时，由 Live 会话反馈已完成的部分，避免引导用户重做。
        if turn.cancelled.is_set() or turn.info.get("action_ok"):
            return
        started = turn.info.get("live_audio_started")
        if self.cfg.tts.backend != "none":
            if not self.speaker.say(unavailable_audio(), gen=turn.gen):
                return
            turn.info["live_audio_started"] = True
            if not started:
                self.events.put(ReplyStarted(turn.id))
        # Live 可能说到一半掉线，保留已经播出的前半段。
        previous = turn.info.get("reply_text", "") if started else ""
        turn.info.update(reply_text=previous + UNAVAILABLE, reply_source="offline_error")
        if self.on_live_caption:
            self.on_live_caption(turn, "model", turn.info["reply_text"])

    async def _speak_live(self, turn: Turn, text: str, progress: bool) -> None:
        """边收 Live 事件边合成。每次放音前检查回合，打断时取消网络请求。"""
        started = bool(turn.info.get("reply_text"))

        def play(pcm: np.ndarray) -> None:
            nonlocal started
            if progress and turn.info.get("live_audio_started"):
                return
            if turn.cancelled.is_set() or not self.speaker.say(pcm, gen=turn.gen, progress=progress):
                raise asyncio.CancelledError
            if not progress and not started:
                started = True
                turn.info["live_audio_started"] = True
                self.events.put(ReplyStarted(turn.id))

        for sentence in split_sentences(clean_for_speech(text)):
            if turn.cancelled.is_set():
                return
            if self.tts is not None and not turn.info.get("live_tts_failed"):
                t0 = time.perf_counter()
                try:
                    if hasattr(self.tts, "synthesize_async"):
                        from catman_io.tts.edge import LiveSpeech

                        audio = LiveSpeech(play)
                        if progress:
                            # 等待提示可能被正文抢先取消。整句就绪才播，避免只说半句。
                            audio.push(await self.tts.synthesize_async(sentence))
                        else:
                            await self.tts.synthesize_async(sentence, cache=False, on_audio=audio.push)
                        audio.finish()
                    else:
                        play(await asyncio.to_thread(self.tts.synthesize, sentence))
                except Exception as exc:
                    log.warning("Live TTS failed: %s", type(exc).__name__)
                    if progress:
                        return
                    turn.info["error"] = "Live TTS failed"
                    turn.info["live_tts_failed"] = True
                turn.info["tts_seconds"] = turn.info.get("tts_seconds", 0.0) + time.perf_counter() - t0
            if progress:
                turn.info["live_progress"] = True
            else:
                if self.tts is None and not turn.info.get("reply_text"):
                    self.events.put(ReplyStarted(turn.id))
                turn.info["reply_text"] = turn.info.get("reply_text", "") + sentence

    def _do_deliver(self, turn: Turn) -> None:
        self._respond(turn, lambda speak: self.responder.deliver(turn, speak))

    def _prompt_played(self, turn: Turn, drained: bool) -> bool:
        return not turn.cancelled.is_set() and (
            self.tts is None
            or (
                drained
                and self.speaker.volume > 0
                and turn.gen in self.speaker.first_audio
                and self.speaker.failed_gen != turn.gen
                and not turn.info.get("live_tts_failed")
                and not turn.info.get("tts_failed")
            )
        )

    def _respond(self, turn: Turn, fn: Callable[[Callable[[str], bool]], Response]) -> None:
        speak = self._speak_for(turn)
        try:
            resp = fn(speak)
        except Exception as e:  # noqa: BLE001
            log.exception("responder failed for turn %s", turn.id)
            resp = Response(ok=False, error=str(e))
            if not turn.cancelled.is_set():
                speak(ERROR_PHRASE)
        turn.info.update(resp.info)
        turn.info["ok"] = resp.ok
        if resp.error:
            turn.info["error"] = resp.error
        if turn.cancelled.is_set():
            return
        if turn.info.get("live_fallback") and turn.info.get("error"):
            self._play_unavailable(turn)
        drained = self.speaker.wait(timeout=120.0)
        if turn.cancelled.is_set():
            return
        needs_prompt = turn.info.get("confirmation") == "pending" or turn.info.get("member_step")
        if needs_prompt and not self._prompt_played(turn, drained):
            # 无声、播放失败或只播了一部分：用户没有听完整个提议，不打开确认窗口。
            turn.cancelled.set()
            self.responder.cancel()
            if not drained:
                self.speaker.stop()
            turn.info.update(ok=False, confirmation="invalid")
            turn.info.setdefault("error", "confirmation prompt not delivered")
            self.events.put(TurnFailed(turn.id, turn.info["error"]))
            return
        if turn.info.get("tts_failed"):
            self.events.put(TurnFailed(turn.id, turn.info["error"]))
        elif (
            (self.live or turn.info.get("live_fallback")) and turn.kind == "voice" and turn.info.get("error")
        ):
            announced = bool(turn.info.get("live_fallback") and turn.info.get("live_audio_started"))
            self.events.put(TurnFailed(turn.id, turn.info["error"], announced=announced))
        elif resp.ok or "reply_text" in turn.info:
            self.events.put(
                ReplyDone(
                    turn.id,
                    followup=resp.followup,
                    sample=turn.info.get("member_step") == "sample",
                    end_session=turn.info.get("intent") == "member" and not resp.followup,
                )
            )
        else:
            self.events.put(TurnFailed(turn.id, resp.error or "no reply"))

    def _do_finish(self, turn: Turn, status: str) -> None:
        if turn.info.get("tier") == "member":
            turn.audio = turn.wake_audio = None
        turn.info["t_first_audio"] = self.speaker.first_audio.pop(turn.gen, None)
        turn.info["t_progress"] = self.speaker.first_progress.pop(turn.gen, None)
        self.turns_done += 1
        log.info("turn %s ended: %s %s", turn.id, status, _latency_summary(turn))
        live = self.live or (self._fallback_live if turn.info.get("live_fallback") else None)
        if live and self.cfg.live.memory.enabled:
            # 继续只归档 Live 问答。规则命中的本地指令不能通过下一次历史注入发往模型。
            if not self.cfg.voiceprint.enabled:
                live.session.memory.remember(turn, status, live.session.responder.ctx.now())
            elif (wake := turn.wake_session) and wake.member:
                wake.memory(self.cfg).remember(turn, status, live.session.responder.ctx.now())
        if self.on_turn is not None:
            self.on_turn(turn, status)


def _latency_summary(turn: Turn) -> str:
    parts = []
    if turn.t_speech_end is not None and turn.info.get("t_first_audio") is not None:
        parts.append(f"first_audio={turn.info['t_first_audio'] - turn.t_speech_end:.2f}s")
    for k in ("asr_seconds", "tts_seconds"):
        if k in turn.info:
            parts.append(f"{k}={turn.info[k]:.2f}")
    return " ".join(parts)


def build_pipeline(
    cfg: Config,
    *,
    input_wav: str | Path | None = None,
    output_wav: str | Path | None = None,
    responder: Responder | None = None,
    realtime: bool = False,
    max_seconds: float | None = None,
    on_status: Callable[[str], None] | None = None,
    on_turn: Callable[[Turn, str], None] | None = None,
    model_paths: list[str] | None = None,
    api: bool = False,
    frames: Any = None,
    output: Any = None,
    stop_source: Callable[[], None] | None = None,
) -> VoicePipeline:
    """按配置把各部件装起来。识别器 / 合成器缺失时降级（只切句不识别 / 只打日志不出声）并警告。

    ``frames`` / ``output`` 可以注入别的音频来源与去处（网页 demo：浏览器麦克风与扬声器），
    不给就按 ``input_wav`` / ``output_wav`` 决定：文件、或者真麦克风 / 真声卡。
    """
    from catman_io.journal import JournalWriter, build_journal
    from catman_io.tts import create_synthesizer
    from catman_io.tts.speaker import ListOutput, SoundDeviceOutput, WavOutput

    clock_ref = ClockRef()
    socket = None
    if cfg.live.enabled:
        from catman_io.stream.gemini import GeminiSocket

        socket = GeminiSocket(cfg.live)

    w = cfg.wakeword
    detector = WakeWordDetector(
        model_paths or w.models or None,
        threshold=w.threshold,
        patience=w.patience,
        cooldown=w.cooldown,
        vad_threshold=w.vad_threshold,
    )
    vad = SileroVAD(threads=cfg.vad.threads)
    options = {}
    if cfg.voice.discovery_url and (
        (socket is None and cfg.asr.backend == "remote") or cfg.tts.backend == "remote"
    ):
        from catman_io.voice import VoiceDiscovery

        options["directory"] = VoiceDiscovery(cfg.voice)
    voiceprints = None
    if cfg.voiceprint.enabled:
        from catman_io.voiceprint.remote import SpeakerClient

        try:
            voiceprints = SpeakerClient(cfg, **options)
        except (ValueError, RuntimeError) as exc:
            log.warning("speaker service unavailable (%s)", type(exc).__name__)
    asr = None
    if socket is None and cfg.asr.backend != "none":
        try:
            from catman_io.asr import create_recognizer

            asr = create_recognizer(cfg, **options)
            if hasattr(asr, "warmup"):
                asr.warmup()
        except Exception as e:  # noqa: BLE001
            if cfg.asr.backend == "remote":
                raise
            log.warning("asr disabled: %s", e)
    tts = None
    try:
        tts = create_synthesizer(cfg, **options)
    except Exception as e:  # noqa: BLE001
        if cfg.tts.backend == "remote":
            raise
        log.warning("tts disabled: %s", e)
    if output is not None:
        pass
    elif output_wav is not None:
        output = WavOutput(output_wav)
    elif input_wav is not None:
        output = ListOutput()
    else:
        output = SoundDeviceOutput(
            cfg.audio.output_device, blocksize=cfg.speaker.blocksize, latency=cfg.speaker.latency
        )
    speaker = Speaker(output, volume=cfg.speaker.volume, blocksize=cfg.speaker.blocksize)
    journal = build_journal(cfg)
    timers = None
    if responder is None:
        from catman_io.responder import build_responder

        responder = build_responder(cfg, speaker=speaker, journal=journal, clock=clock_ref)
        timers = responder.ctx.timers
    live = None
    if socket is not None:
        from catman_io.stream.session import LiveSession, LiveWorker

        live = LiveWorker(LiveSession(responder, socket))
    user_on_turn = on_turn
    writer = JournalWriter(journal, cfg) if journal is not None else None

    def on_turn(turn: Turn, status: str) -> None:  # type: ignore[no-redef]
        if writer is not None and turn.info.get("tier") != "member":
            try:
                writer(turn, status)
            except Exception:  # noqa: BLE001
                log.exception("journal write failed for %s", turn.id)
        if user_on_turn is not None:
            user_on_turn(turn, status)

    if frames is not None:
        pass
    elif input_wav is not None:
        frames = WavFrames(input_wav, channel=cfg.audio.channel)
    else:
        from catman_io.audio.capture import MicCapture

        a = cfg.audio
        mic = MicCapture(device=a.device, channel=a.channel, sample_rate=a.sample_rate).start()
        frames = mic.frames()
        stop_source = mic.stop
    pipe = VoicePipeline(
        cfg,
        frames=frames,
        detector=detector,
        vad=vad,
        speaker=speaker,
        responder=responder,
        asr=asr,
        tts=tts,
        on_turn=on_turn,
        on_status=on_status,
        stop_source=stop_source,
        realtime=realtime,
        max_seconds=max_seconds,
        timers=timers,
        clock_ref=clock_ref,
        live=live,
        voiceprints=voiceprints,
    )
    if tts is not None and hasattr(tts, "prewarm") and hasattr(responder, "ctx"):
        threading.Thread(
            target=_prewarm, args=(tts, cfg, pipe._stop), name="tts-prewarm", daemon=True
        ).start()
    if api and cfg.api.enabled and hasattr(responder, "router"):
        try:
            from catman_io.api import ApiServer, make_app, resolve_api_token

            app = make_app(
                cfg=cfg,
                store=responder.router.store,
                journal=journal,
                token=resolve_api_token(cfg),
                status=pipe.status,
            )
            pipe.api = ApiServer(app, cfg.api.host, cfg.api.port)
        except ImportError as e:
            log.warning("api disabled: %s (pip install 'catman-io[demo]')", e)
    return pipe


def _prewarm(tts: Any, cfg: Config, stop: threading.Event) -> None:
    """只允许一个后台预热线程发请求，关闭页面后不再请求下一条，也不持有整条流水线。"""
    from catman_io import responder as r

    phrases = [ERROR_PHRASE, r.NO_BRAIN_PHRASE, r.BRAIN_ERROR_PHRASE, r.DELEGATED_PHRASE, r.NO_CATMAN_PHRASE]
    if cfg.live.enabled or cfg.hybrid_enabled:
        from catman_io.stream.session import BUSY, PROGRESS, UNAVAILABLE, UNCLEAR
        from catman_io.stream.tools import MEMORY_FORGOTTEN, MEMORY_SAVED, MEMORY_TEMPORARY, teaching_phrases

        phrases = [PROGRESS, UNAVAILABLE, UNCLEAR, BUSY, ERROR_PHRASE]
        if cfg.live.memory.enabled:
            phrases += [MEMORY_SAVED, MEMORY_TEMPORARY, MEMORY_FORGOTTEN]
        phrases += [f"好，{n}分鐘後叫你。" for n in ("五", "十", "三", "一", "十五", "二十")]
        phrases += teaching_phrases()
    phrases += [
        "大聲咗。",
        "細聲咗。",
        "取消咗。",
        "而家冇計時緊。",
        "頭先冇講嘢。",
        "要計幾耐呀？",
        "時間到喇",
    ]
    if not _prewarm_lock.acquire(blocking=False):
        return
    try:
        n = tts.prewarm(t for t in phrases if not stop.is_set())
        if n:
            log.info("tts prewarm: %d phrase(s) synthesized", n)
    except Exception as e:  # noqa: BLE001
        log.warning("tts prewarm failed: %s", e)
    finally:
        _prewarm_lock.release()
