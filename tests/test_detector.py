"""检测器测试。需要 openWakeWord 的基础模型（首次运行会联网下载约 5 MB），下载不了就跳过。"""

import numpy as np
import pytest

from catman_io.audio.frames import FRAME_SAMPLES, FRAME_SECONDS, iter_frames
from catman_io.vad import SileroVAD
from catman_io.wakeword import Detection, WakeWordDetector, bundled_models, ensure_base_models


@pytest.fixture(scope="module")
def base_models():
    try:
        ensure_base_models(quiet=True)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"openWakeWord base models unavailable: {e}")


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    """一个随机初始化的分类器，只用来测流式接口。"""
    torch = pytest.importorskip("torch")
    from training.wakeword.model import WakeWordNet, export_onnx

    torch.manual_seed(0)
    return export_onnx(WakeWordNet(layer_size=8).eval(), tmp_path_factory.mktemp("m") / "tiny.onnx")


def test_process_accepts_int16_and_float(base_models, tiny_model):
    det = WakeWordDetector([tiny_model], threshold=2.0)  # 阈值 2 永远不触发
    assert det.names == ["tiny"]
    rng = np.random.default_rng(0)
    for _ in range(10):
        assert det.process(rng.integers(-3000, 3000, FRAME_SAMPLES, dtype=np.int16)) == []
    assert det.process(rng.uniform(-0.1, 0.1, FRAME_SAMPLES).astype(np.float32)) == []
    assert 0.0 <= det.last_scores["tiny"] <= 1.0
    assert det.stream_time == pytest.approx(11 * 0.08)
    det.reset()
    assert det.stream_time == 0


def test_cooldown_and_patience(base_models, tiny_model):
    det = WakeWordDetector([tiny_model], threshold=0.0, patience=3, cooldown=1.0)
    rng = np.random.default_rng(1)
    fired = []
    for _ in range(30):
        fired += det.process(rng.integers(-3000, 3000, FRAME_SAMPLES, dtype=np.int16))
    # 前 5 帧 openWakeWord 输出恒为 0，之后每帧都 ≥ 0 → patience 满足；冷却 1 s = 12.5 帧
    assert fired and all(isinstance(d, Detection) for d in fired)
    times = [d.stream_time for d in fired]
    assert all(b - a >= 1.0 - 1e-9 for a, b in zip(times[:-1], times[1:], strict=True))


@pytest.mark.skipif(not bundled_models(), reason="no bundled wake-word model")
def test_bundled_model_on_sample_clips(base_models):
    """随包模型应该认出合成的「小貓人」（正常语速和 +100% 快语速），并且不被静音 / 「小貓」/ 日常句子触发。"""
    from pathlib import Path

    from catman_io.audio.frames import read_wav

    data = Path(__file__).parent / "data"

    def padded(name: str) -> np.ndarray:
        silence = np.zeros(16000, dtype=np.int16)
        return np.concatenate([silence, read_wav(data / name), silence])

    det = WakeWordDetector(threshold=0.5)
    for name in ("positive_siu_maau_jan_hiugaai.wav", "positive_siu_maau_jan_fast_wanlung.wav"):
        det.reset()
        assert det.process_audio(padded(name)), f"should detect the wake word in {name}"
    for name in ("negative_siu_maau_hiugaai.wav", "negative_weather_wanlung.wav"):
        det.reset()
        assert det.process_audio(padded(name)) == [], f"should not trigger on {name}"
    det.reset()
    assert det.process_audio(np.zeros(16000 * 3, dtype=np.int16)) == []


@pytest.mark.skipif(not bundled_models(), reason="no bundled wake-word model")
def test_gated_wake_after_silence(base_models):
    """待机后普通和快速唤醒都要命中，近音短句和无关语音都应忽略。"""
    from catman_io.audio.frames import read_wav

    det, vad = WakeWordDetector(), SileroVAD()
    silence = np.zeros(16000, dtype=np.int16)
    for name in (
        "positive_siu_maau_jan_fast_wanlung",
        "negative_siu_maau_hiugaai",
        "negative_weather_wanlung",
        "positive_siu_maau_jan_hiugaai",
    ):
        clip = read_wav(f"tests/data/{name}.wav")
        fired = []
        for frame in iter_frames(np.concatenate([silence, silence, silence, clip, silence])):
            detections, _ = det.process_with_vad(frame, vad, gate_threshold=0.1)
            fired.extend(detections)
        assert bool(fired) == name.startswith("positive"), name


@pytest.fixture
def recording_detector(monkeypatch, tmp_path):
    """用帧的第一个采样点标记顺序，正值代表高分，不需要模型文件。"""
    import openwakeword

    seen = []

    class Model:
        models = {"test": None}

        def predict(self, frame):
            seen.append(int(frame[0]))
            return {"test": float(frame[0] > 0)}

        def reset(self):
            seen.clear()

    monkeypatch.setattr("catman_io.wakeword.detector.ensure_base_models", lambda quiet: None)
    monkeypatch.setattr(openwakeword, "Model", lambda **kwargs: Model())
    return WakeWordDetector([tmp_path]), seen


def test_gate_replays_in_order_with_bounded_work(recording_detector):
    det, seen = recording_detector
    frame = np.zeros(FRAME_SAMPLES, np.int16)
    for i in range(1, 11):
        frame[0] = i
        assert not det.process(frame, speech=False)
    assert not seen and det.stream_time == pytest.approx(10 * FRAME_SECONDS)
    hits = []
    for i in range(11, 16):
        frame[0] = i
        hits.extend(det.process(frame, speech=i == 11))
        assert len(seen) == (i - 10) * 2
    assert seen == list(range(6, 16))  # 起声前 5 帧 + 起声及之后 4 帧
    assert [h.stream_time for h in hits] == pytest.approx([6 * FRAME_SECONDS])
    assert det.stream_time == pytest.approx(15 * FRAME_SECONDS)


def test_gate_threshold_and_bypass(recording_detector):
    det, seen = recording_detector
    modes = []

    class Vad:
        def process(self, frame, *, whole_frame=False):
            modes.append(whole_frame)
            return 0.1

    vad = Vad()
    frame = np.zeros(FRAME_SAMPLES, np.int16)
    _, prob = det.process_with_vad(frame, vad, gate_threshold=0.2)
    assert prob == 0.1 and not seen
    det.process_with_vad(frame, vad, gate_threshold=0.1)
    assert seen == [0, 0] and modes == [True, True]  # 补帧只跑唤醒模型
    det.reset()
    det.process_with_vad(frame, vad, gate_threshold=0)
    assert seen == [0] and modes[-1] is False


def test_gate_hangover_cooldown_and_reset(recording_detector):
    det, seen = recording_detector
    det.configure(cooldown=4)
    frame = np.ones(FRAME_SAMPLES, dtype=np.int16)
    assert det.process(frame)
    for _ in range(25):
        assert not det.process(frame, speech=False)
    assert len(seen) == 26 and det.last_scores["test"] == 1
    for _ in range(40):
        assert not det.process(frame, speech=False)
    assert len(seen) == 26 and det.last_scores["test"] == 0
    assert det.process(frame)  # 即使没打分，4 秒冷却期也已经过去
    det.reset()
    assert det.stream_time == 0 and det.last_scores["test"] == 0
    assert not det.process(frame, speech=False) and not seen
    det.reset()
    assert det.process(frame) and seen == [1]


def test_gate_breaks_patience_across_skipped_frames(recording_detector):
    det, _ = recording_detector
    det.configure(patience=2)
    quiet = np.zeros(FRAME_SAMPLES, dtype=np.int16)
    high = np.ones_like(quiet)
    det.process(quiet)
    for _ in range(24):
        det.process(quiet, speech=False)
    assert not det.process(high, speech=False)
    for frame in [quiet, high, quiet, quiet, quiet, quiet]:
        det.process(frame, speech=False)
    assert not det.process(quiet)
