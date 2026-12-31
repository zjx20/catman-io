"""整条管线离线跑：真唤醒模型 + 真 silero + 假识别 / 假合成 / 内存扬声器。"""

import json
import wave
from pathlib import Path

import numpy as np
import pytest

from catman_io.asr import Transcript
from catman_io.audio.frames import read_wav
from catman_io.config import Config
from catman_io.dialog import Turn
from catman_io.pipeline import EchoResponder, Response, VoicePipeline, WavFrames
from catman_io.tts.speaker import ListOutput, Speaker
from catman_io.vad import SileroVAD
from catman_io.wakeword import WakeWordDetector, bundled_models, ensure_base_models


@pytest.fixture(scope="module")
def models():
    try:
        ensure_base_models(quiet=True)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"openWakeWord base models unavailable: {e}")
    if not bundled_models():
        pytest.skip("no bundled wake-word model")


class FakeASR:
    def __init__(self, text="而家幾點"):
        self.text = text
        self.calls = 0

    def transcribe(self, audio):
        self.calls += 1
        return Transcript(self.text, duration=len(audio) / 16000, elapsed=0.01)


class FakeTTS:
    def __init__(self):
        self.texts = []

    def synthesize(self, text):
        self.texts.append(text)
        return np.full(4800, 3000, dtype=np.int16)  # 0.3 s


class CountingResponder:
    def __init__(self, reply="宜家三點半。"):
        self.reply = reply
        self.turns = []
        self.cancelled = 0

    def respond(self, turn, transcript, speak):
        self.turns.append(transcript.text)
        speak(self.reply)
        return Response(info={"intent": "time.now"})

    def deliver(self, turn, speak):
        speak("時間到")
        return Response()

    def cancel(self):
        self.cancelled += 1


def make_wav(path, *parts):
    audio = np.concatenate(parts)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(audio.tobytes())
    return path


def build(tmp_path, wav, responder, asr, tts, **dialog):
    cfg = Config.load(None)
    cfg.data_dir = str(tmp_path)
    for k, v in dialog.items():
        setattr(cfg.dialog, k, v)
    out = ListOutput()
    speaker = Speaker(out, volume=1.0)
    ended = []
    pipe = VoicePipeline(
        cfg,
        frames=WavFrames(wav),
        detector=WakeWordDetector(),
        vad=SileroVAD(),
        speaker=speaker,
        responder=responder,
        asr=asr,
        tts=tts,
        on_turn=lambda turn, status: ended.append((turn, status)),
    )
    return pipe, out, ended


def test_wake_utterance_reply_end_to_end(tmp_path, models):
    wake = read_wav("tests/data/positive_siu_maau_jan_hiugaai.wav")
    sentence = read_wav("tests/data/negative_weather_wanlung.wav")
    gap = np.zeros(int(0.4 * 16000), dtype=np.int16)
    wav = make_wav(tmp_path / "in.wav", gap, wake, gap, sentence, gap)
    responder = CountingResponder()
    asr, tts = FakeASR("今日天氣點"), FakeTTS()
    pipe, out, ended = build(tmp_path, wav, responder, asr, tts, followup_seconds=1.0)
    pipe.run()
    assert responder.turns == ["今日天氣點"] and asr.calls == 1
    assert tts.texts == ["宜家三點半。"]
    assert [s for _, s in ended] == ["ok"]
    turn: Turn = ended[0][0]
    assert turn.info["asr_text"] == "今日天氣點" and turn.info["reply_text"] == "宜家三點半。"
    assert turn.info["intent"] == "time.now" and turn.info["t_first_audio"] is not None
    assert turn.wake_audio is not None and len(turn.wake_audio) > 16000
    assert turn.t_speech_end is not None and turn.info["t_first_audio"] >= turn.t_speech_end
    # 播出的声音里有唤醒提示音和一句回复（0.3 s）
    assert len(out.audio) >= 4800
    assert pipe.turns_done == 1


def test_no_speech_after_wake(tmp_path, models):
    wake = read_wav("tests/data/positive_siu_maau_jan_hiugaai.wav")
    gap = np.zeros(int(0.5 * 16000), dtype=np.int16)
    wav = make_wav(tmp_path / "in.wav", gap, wake, gap)
    responder = CountingResponder()
    pipe, out, ended = build(tmp_path, wav, responder, FakeASR(), FakeTTS(), followup_seconds=0.0)
    pipe.run()
    assert responder.turns == [] and [s for _, s in ended] == ["no_speech"]


def test_empty_transcript_reprompts_then_ends(tmp_path, models):
    wake = read_wav("tests/data/positive_siu_maau_jan_hiugaai.wav")
    sentence = read_wav("tests/data/negative_weather_wanlung.wav")
    gap = np.zeros(int(0.4 * 16000), dtype=np.int16)
    pause = np.zeros(int(1.2 * 16000), dtype=np.int16)  # 比尾静音 600 ms 长，才算两句
    wav = make_wav(tmp_path / "in.wav", gap, wake, gap, sentence, pause, sentence, gap)
    asr = FakeASR("")
    pipe, out, ended = build(tmp_path, wav, EchoResponder(), asr, FakeTTS(), followup_seconds=0.0)
    pipe.run()
    assert asr.calls == 2 and [s for _, s in ended] == ["empty"]


def test_echo_responder_and_max_seconds(tmp_path, models):
    gap = np.zeros(int(5 * 16000), dtype=np.int16)
    wav = make_wav(tmp_path / "in.wav", gap)
    pipe, out, ended = build(tmp_path, wav, EchoResponder(), FakeASR(), FakeTTS())
    pipe.max_seconds = 2.0
    pipe.run()
    assert pipe.frames_seen == 25 and ended == []


def test_timer_fires_through_the_pipeline(tmp_path, models):
    from unittest.mock import Mock

    from catman_io.journal import Journal, JournalWriter
    from catman_io.responder import build_responder

    wake = read_wav("tests/data/positive_siu_maau_jan_hiugaai.wav")
    sentence = read_wav("tests/data/negative_weather_wanlung.wav")
    gap = np.zeros(int(0.4 * 16000), dtype=np.int16)
    pause = np.zeros(2 * 16000, dtype=np.int16)
    wav = make_wav(tmp_path / "in.wav", gap, wake, gap, sentence, pause, sentence, gap)
    cfg = Config.load(None)
    cfg.data_dir = str(tmp_path)
    cfg.dialog.followup_seconds = 1.0
    out = ListOutput()
    speaker = Speaker(out, volume=1.0)
    journal = Journal(tmp_path / "journal")
    responder = build_responder(cfg, speaker=speaker, journal=journal)
    writer = JournalWriter(journal, cfg)
    ended = []

    def on_turn(turn, status):
        if not ended:
            assert not responder.ctx.timers.pending()
        writer(turn, status)
        ended.append((turn.kind, status))

    tts = FakeTTS()
    pipe = VoicePipeline(
        cfg,
        frames=WavFrames(wav),
        detector=WakeWordDetector(),
        vad=SileroVAD(),
        speaker=speaker,
        responder=responder,
        asr=Mock(transcribe=Mock(side_effect=[Transcript("計時兩秒"), Transcript("確認")])),
        tts=tts,
        on_turn=on_turn,
        timers=responder.ctx.timers,
    )
    responder.ctx.clock = pipe.clock
    pipe.run()
    assert tts.texts == ["要幫你計兩秒，確認開始嗎？", "好，兩秒後叫你。", "兩秒到喇"]
    assert ended == [("voice", "ok"), ("voice", "ok"), ("alarm", "ok")]
    recs = journal.records()
    assert [r["turn_kind"] for r in recs] == ["voice", "voice", "alarm"] and recs[0]["intent"] == "timer.set"
    assert recs[0]["confirmation"] == "pending" and "action_ok" not in recs[0]
    assert recs[1]["confirmation"] == "confirmed" and recs[1]["action_ok"]
    assert (
        recs[0]["slots"] == {"duration": 2}
        and recs[0]["lat_first_audio_ms"] is not None
        and recs[0]["flags"] == []
    )


def test_live_pipeline_wake_real_vad_no_local_asr(tmp_path, models, monkeypatch):
    """真实唤醒和端点。验证先推帧、后收口，绝不往外发整段待机录音。"""
    from catman_io.pipeline import build_pipeline
    from tests.test_live import FakeSocket, call, transcript

    wake = read_wav("tests/data/positive_siu_maau_jan_hiugaai.wav")
    sentence = read_wav("tests/data/negative_weather_wanlung.wav")
    gap = np.zeros(8000, dtype=np.int16)
    pause = np.zeros(2 * 16000, dtype=np.int16)
    path = make_wav(tmp_path / "live.wav", gap, sentence, gap, wake, gap, sentence, pause, sentence, gap)
    sock = FakeSocket()
    sock.events.extend(
        [
            *transcript("幫我計五分鐘"),
            call(duration=300),
            *transcript("確認"),
            call("confirm_action", accept=True),
        ]
    )
    monkeypatch.setattr("catman_io.stream.gemini.GeminiSocket", lambda _: sock)
    monkeypatch.setattr("catman_io.asr.create_recognizer", lambda _: pytest.fail("unexpected local ASR"))
    tts = FakeTTS()
    clocks = []
    tts.prepare_clock = clocks.append
    monkeypatch.setattr("catman_io.tts.create_synthesizer", lambda _: tts)
    cfg = Config(data_dir=str(tmp_path))
    cfg.live.enabled = True
    cfg.live.memory.enabled = True
    cfg.live.prewarm_clock = True
    cfg.dialog.followup_seconds = 0
    cfg.dialog.earcons = False
    cfg.journal.save_audio = False
    out = ListOutput()
    done = []
    pipe = build_pipeline(cfg, input_wav=path, output=out, on_turn=lambda t, s: done.append((t, s)))
    assert pipe.asr is None and not sock.created
    pipe.run()
    assert [s for _, s in done] == ["ok", "ok"]
    turn = done[0][0]
    assert len(sock.inputs) > 2 and b"".join(sock.inputs) == b"".join(t.audio.tobytes() for t, _ in done)
    assert len(turn.audio) < len(sentence) + 16000 and len(sock.created) == 1
    assert len(clocks) == 2 and all(text.startswith("而家") for text in clocks)
    assert tts.texts == ["要幫你計五分鐘，確認開始嗎？", "好，五分鐘後叫你。"] and len(out.audio) == 9600
    assert not sock.connected and not pipe._worker.is_alive()
    assert [t.seconds for t in pipe.timers.pending()] == [300]
    assert not list(cfg.journal_dir.rglob("*.wav"))
    record, confirmed = [
        json.loads(line) for line in (tmp_path / "history.jsonl").read_text("utf-8").splitlines()
    ]
    assert set(record) == {"at", "user", "assistant", "kind"} and record["kind"] == "command"
    assert record["user"] == "幫我計五分鐘" and record["assistant"] == "要幫你計五分鐘，確認開始嗎？"
    assert confirmed["user"] == "確認" and confirmed["assistant"] == "好，五分鐘後叫你。"


def test_run_live_only_skips_remote_asr_without_token(tmp_path, models, monkeypatch, capsys):
    """即使远程配置开启了故障切换，也不应建立 ASR 连接或要求 VPS 凭证。"""
    from catman_io.asr.protocol import TOKEN_ENV
    from catman_io.cli import main
    from tests.test_live import FakeSocket, call, transcript

    config = Path("config.remote.yaml").resolve()
    wake = read_wav("tests/data/positive_siu_maau_jan_hiugaai.wav")
    speech = read_wav("tests/data/negative_weather_wanlung.wav")
    gap = np.zeros(8000, dtype=np.int16)
    wav = make_wav(tmp_path / "input.wav", gap, wake, gap, speech, gap)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(TOKEN_ENV, raising=False)
    monkeypatch.delenv(TOKEN_ENV + "_FILE", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "local-test-live")
    monkeypatch.setattr("catman_io.asr.create_recognizer", lambda _: pytest.fail("unexpected ASR"))
    sock = FakeSocket()
    sock.events.extend([*transcript("幫我計五分鐘"), call(duration=300)])
    monkeypatch.setattr("catman_io.stream.gemini.GeminiSocket", lambda _: sock)
    assert main(["run", "-c", str(config), "--live-only", "--wav", str(wav), "--no-tts"]) == 0
    assert len(sock.created) == 1 and len(sock.inputs) > 1
    assert "要幫你計五分鐘，確認開始嗎？" in capsys.readouterr().out
