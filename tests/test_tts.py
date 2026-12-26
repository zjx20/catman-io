import os

import numpy as np
import pytest

from catman_io.tts import clean_for_speech, create_synthesizer, split_sentences


def test_split_sentences_keeps_punctuation_and_soft_breaks_long_ones():
    assert split_sentences("而家三點半。聽日落雨！你好嗎？") == ["而家三點半。", "聽日落雨！", "你好嗎？"]
    assert split_sentences("第一行\n第二行") == ["第一行", "第二行"]
    long = "，".join(["好長嘅一句話"] * 12)
    parts = split_sentences(long, max_len=20)
    assert len(parts) > 3 and all(len(p) <= 27 for p in parts)
    assert split_sentences("……。！") == []


def test_clean_for_speech_strips_markdown_links_emoji_and_wake_word():
    text = (
        "## 今日天氣\n\n- **晴**，28 度 😀\n- 詳情見 [天文台](https://hko.gov.hk) 或 https://x.y/z\n\n"
        "```py\nprint(1)\n```\n小貓人幫到你 🎉"
    )
    out = clean_for_speech(text)
    assert "**" not in out and "#" not in out and "http" not in out and "😀" not in out
    assert "天文台" in out and "一個連結" in out and "略過一段代碼" in out
    assert "小貓人" not in out and "貓人幫到你" in out
    assert out.startswith("今日天氣")


def test_clean_for_speech_truncates_at_sentence_boundary():
    text = "第一句好長好長好長。" * 40
    out = clean_for_speech(text, max_chars=50)
    assert out.endswith("。……") and len(out) <= 55


def test_create_synthesizer_none_backend():
    from catman_io.config import Config

    cfg = Config.load(None)
    cfg.tts.backend = "none"
    assert create_synthesizer(cfg) is None
    cfg.tts.backend = "bogus"
    with pytest.raises(ValueError):
        create_synthesizer(cfg)


def test_missing_edge_dependencies_fail_before_prewarm(monkeypatch):
    from catman_io.config import Config

    monkeypatch.setattr("catman_io.tts.find_spec", lambda name: None if name == "edge_tts" else True)
    with pytest.raises(RuntimeError, match=r"catman-io\[tts\]"):
        create_synthesizer(Config())


def test_live_speech_trims_only_ends_across_audio_chunks():
    from catman_io.tts.edge import LiveSpeech

    # 首字和末字分布在两块，中间慢速跟读的停顿必须完整留下。
    quiet = np.full(16000, 10, dtype=np.int16)
    voice = np.array([-32768, -55, 34, 32767], dtype=np.int16)
    pcm = np.concatenate([quiet, voice, quiet, voice, quiet])
    chunks = []
    stream = LiveSpeech(chunks.append)
    for chunk in np.array_split(pcm, 20):
        stream.push(chunk)
    stream.finish()
    want = np.concatenate([quiet[-1280:], voice, quiet, voice, quiet[:2560]])
    np.testing.assert_array_equal(np.concatenate(chunks), want)
    silent = LiveSpeech(chunks.append)
    silent.push(quiet)
    with pytest.raises(RuntimeError, match="silence"):
        silent.finish()


def test_clock_prewarm_is_bounded_and_matches_exact_action_reply(monkeypatch, tmp_path):
    import asyncio
    import threading

    from catman_io.tts.edge import EdgeTTS

    tts = EdgeTTS(cache_dir=tmp_path)
    fetched = []
    ready = threading.Event()

    async def fetch(text, on_audio):
        fetched.append(text)
        if text == "而家朝早九點正。":
            ready.set()
        return np.full(1280, len(fetched), np.int16)

    monkeypatch.setattr(tts, "_fetch", fetch)
    now = "而家朝早九點正。"
    tts.prepare_clock(now)
    assert ready.wait(2)
    tts.prepare_clock(now)
    parts = []
    asyncio.run(tts.synthesize_async(now, cache=False, on_audio=parts.append))
    assert fetched == [now] and len(parts) == 1 and (parts[0] == 1).all()
    next_minute = "而家朝早九點零一分。"
    pcm = asyncio.run(tts.synthesize_async(next_minute, cache=False))
    assert fetched == [now, next_minute] and (pcm == 2).all()
    assert not list(tmp_path.iterdir())


@pytest.mark.network
def test_edge_tts_synthesizes_and_caches(tmp_path):
    pytest.importorskip("edge_tts")
    from catman_io.tts.edge import EdgeTTS

    tts = EdgeTTS("zh-HK-HiuMaanNeural", cache_dir=tmp_path)
    pcm = tts.synthesize("你好，我係貓人。")
    assert pcm.dtype == np.int16 and 0.5 < len(pcm) / 16000 < 5
    assert tts.last_fetch_seconds > 0
    assert len(list(tmp_path.glob("*.wav"))) == 1
    again = tts.synthesize("你好，我係貓人。")
    assert tts.last_fetch_seconds == 0.0 and len(again) == len(pcm)
    assert os.path.getsize(next(tmp_path.glob("*.wav"))) > 1000


def test_edge_live_chunks_stop_on_failure_and_do_not_cache(monkeypatch, tmp_path):
    import asyncio

    import edge_tts

    from catman_io.tts import edge

    attempts = []
    audio = []

    class Source:
        def __init__(self, *args, **kwargs):
            attempts.append(1)

        async def stream(self):
            for _ in range(6):
                yield {"type": "audio", "data": b"x" * 720}
            assert len(audio) == 1
            raise ConnectionError("closed mid-sentence")

    monkeypatch.setattr(edge_tts, "Communicate", Source)
    monkeypatch.setattr(edge, "decode_mp3", lambda data: np.arange(len(data), dtype=np.int16))
    tts = edge.EdgeTTS(cache_dir=tmp_path)
    with pytest.raises(RuntimeError, match="edge-tts failed"):
        asyncio.run(tts.synthesize_async("試吓。", cache=False, on_audio=audio.append))
    assert len(attempts) == 1 and len(audio) == 1 and not list(tmp_path.iterdir())


def test_edge_live_prefix_fallback(monkeypatch, tmp_path):
    import asyncio

    import edge_tts

    from catman_io.tts import edge

    class Source:
        def __init__(self, *args, **kwargs):
            pass

        async def stream(self):
            yield {"type": "metadata"}
            for _ in range(21):
                yield {"type": "audio", "data": b"x" * 720}

    def decode(data):
        if len(data) < 3700:
            raise RuntimeError("not enough data")
        return np.arange(len(data), dtype=np.int16)

    monkeypatch.setattr(edge_tts, "Communicate", Source)
    monkeypatch.setattr(edge, "decode_mp3", decode)
    tts = edge.EdgeTTS(cache_dir=tmp_path)
    audio = []
    pcm = asyncio.run(tts.synthesize_async("試一試。", cache=False, on_audio=audio.append))
    assert len(audio) == 3 and np.array_equal(np.concatenate(audio), pcm)
    assert not list(tmp_path.iterdir())


@pytest.mark.network
def test_edge_stream_matches_full_and_cached_audio(tmp_path):
    import asyncio

    from catman_io.tts.edge import EdgeTTS

    tts = EdgeTTS(cache_dir=tmp_path)
    parts = []
    text = "廣東話可以講，唔該幫我計五分鐘呀。你試吓講一次吖。"
    full = asyncio.run(tts.synthesize_async(text, on_audio=parts.append))
    assert len(parts) > 1 and np.array_equal(np.concatenate(parts), full)
    parts.clear()
    cached = asyncio.run(tts.synthesize_async(text, cache=False, on_audio=parts.append))
    assert len(parts) == 1 and np.array_equal(cached, full) and np.array_equal(parts[0], full)


def test_live_slow_start_retries_inside_original_budget_without_replaying(monkeypatch):
    import asyncio

    import edge_tts

    from catman_io.tts import edge

    events = []

    class Source:
        def __init__(self, *args, **kwargs):
            pass

        async def stream(self):
            events.append("start")
            if len(events) == 1:
                yield {"type": "metadata"}
                try:
                    await asyncio.Event().wait()
                finally:
                    events.append("cancel")
            yield {"type": "audio", "data": b"x" * 4200}

    monkeypatch.setattr(edge_tts, "Communicate", Source)
    monkeypatch.setattr(edge, "decode_mp3", lambda data: np.arange(len(data), dtype=np.int16))
    tts = edge.EdgeTTS(timeout=0.4, retries=1)
    parts = []
    full = asyncio.run(tts.synthesize_async("我記低咗喇。", cache=False, on_audio=parts.append))
    assert events == ["start", "cancel", "start"]
    np.testing.assert_array_equal(np.concatenate(parts), full)


def test_first_packet_timeout_does_not_cut_off_speech_in_progress():
    import asyncio

    from catman_io.tts.edge import _audio_packets

    async def source():
        yield {"type": "audio", "data": b"first"}
        await asyncio.sleep(0.06)
        yield {"type": "audio", "data": b"last"}

    async def collect():
        return [chunk async for chunk in _audio_packets(source(), 0.03)]

    assert asyncio.run(collect()) == [b"first", b"last"]
