"""只测试流式采样、离线加载和预热。默认不安装 Pokka 或下载模型。"""

import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import soxr

from catman_io.audio.frames import SAMPLE_RATE, to_int16
from catman_io.tts import pokka, pokka_model


@pytest.mark.parametrize("n", [1, 245, 48000, 48251])
def test_resampling_matches_whole_sentence_including_tail(n):
    wave = np.random.default_rng(71).normal(0, 0.25, n).astype(np.float32)
    chunks = iter(np.array_split(wave, 47))
    actual = np.frombuffer(b"".join(pokka.resample_stream(chunks)), dtype="<i2")
    reference = soxr.resample(wave, pokka.NATIVE_RATE, SAMPLE_RATE, quality="HQ")
    np.testing.assert_allclose(actual, to_int16(reference), atol=1, rtol=0)


def test_stream_early_pcm_clipping_and_data_validation():
    def generate():
        yield np.full(12000, 1.5, dtype=np.float32)
        raise AssertionError("second chunk consumed too early")

    packets = pokka.resample_stream(generate())
    packet = np.frombuffer(next(packets), dtype="<i2")
    assert packet.size > 0 and packet.max() == 32767
    packets.close()
    for invalid in [np.zeros((2, 3)), np.array([np.nan]), np.array([np.inf])]:
        with pytest.raises(ValueError, match="invalid model PCM"):
            list(pokka.resample_stream(iter([invalid])))


def test_pinned_assets_on_startup(tmp_path):
    name, digest = next(iter(pokka_model._FILES.items()))
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum mismatch"):
        pokka_model.verify_model(tmp_path)
    assert len(digest) == 64
    assert {"model.safetensors", "voices/presets/ko-f.safetensors", "voices/ATTRIBUTION.md"} <= (
        pokka_model._FILES.keys()
    )


def test_cpu_only_warmup_and_release_generator_on_cancel(monkeypatch, tmp_path):
    monkeypatch.setenv("RAYON_NUM_THREADS", "7")
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    closed = []

    def generate(text, *, lang, voice, temp, seed):
        assert (lang, voice) == ("yue", "ko-f")
        try:
            yield np.full(12000, 0.25, dtype=np.float32)
            yield np.zeros(800, dtype=np.float32)
        finally:
            closed.append(text)

    def load(root, backend):
        assert root == tmp_path and backend == "cpu"
        assert os.environ["RAYON_NUM_THREADS"] == "2"
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        return SimpleNamespace(SAMPLE_RATE=24000, backend=backend, stream=generate)

    monkeypatch.setattr(pokka, "verify_model", Mock())
    monkeypatch.setitem(sys.modules, "pokka", SimpleNamespace(PokkaTTS=SimpleNamespace(from_pretrained=load)))
    model = pokka.Pokka(tmp_path, threads=2)
    pokka.verify_model.assert_called_once_with(tmp_path)
    model.warmup()
    sentence = model.stream("早晨。")
    assert next(sentence)
    sentence.close()
    assert len(closed) == 2 and closed[-1] == "早晨。"
    model.engine.stream = lambda *a, **kw: (np.zeros(2400, np.float32) for _ in range(3))
    with pytest.raises(RuntimeError, match="no audible PCM"):
        model.warmup()
