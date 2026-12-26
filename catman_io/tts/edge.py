"""edge-tts 粤语合成：按句请求，MP3 解码成 16 kHz PCM，磁盘缓存固定短语。

Live 模式先解码已收到的前缀，后续只播放未发出的采样点。
证书：edge-tts 写死用 certifi，这里尊重
``SSL_CERT_FILE``（公司代理 / 自签 CA 环境）。
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import logging
import os
import ssl
import tempfile
import threading
import time
import wave
from collections.abc import AsyncIterator, Callable, Iterable
from concurrent.futures import Future
from pathlib import Path

import numpy as np

from catman_io.audio.frames import SAMPLE_RATE, read_wav, resample, to_int16
from catman_io.config import websocket_proxy

log = logging.getLogger(__name__)

_ssl_done = False
AudioCallback = Callable[[np.ndarray], None]


class LiveSpeech:
    """只裁整句首尾的静音，句中停顿原样保留。Edge 每句开头和结尾有时合计多出一秒多。"""

    _LEAD = SAMPLE_RATE * 80 // 1000
    _TAIL = SAMPLE_RATE * 160 // 1000

    def __init__(self, play: AudioCallback):
        self.play = play
        self._started = False
        self._pending = np.zeros(0, np.int16)

    def push(self, pcm: np.ndarray) -> None:
        if self._pending.size:
            pcm = np.concatenate((self._pending, pcm))
        active = np.flatnonzero((pcm > 48) | (pcm < -48))
        if not active.size:
            self._pending = pcm if self._started else pcm[-self._LEAD :]
            return
        start = 0 if self._started else max(0, active[0] - self._LEAD)
        end = active[-1] + 1
        self.play(pcm[start:end])
        self._started = True
        # 只有看见下一段人声，才知道末尾这段安静是停顿还是句末留白。
        self._pending = pcm[end:]

    def finish(self) -> None:
        if not self._started:
            raise RuntimeError("Edge TTS returned silence")
        if self._pending.size:
            self.play(self._pending[: self._TAIL])


def _setup_ssl() -> None:
    global _ssl_done
    if _ssl_done:
        return
    _ssl_done = True
    cafile = os.environ.get("SSL_CERT_FILE")
    if not cafile:
        return
    try:
        import edge_tts.communicate as ec

        if hasattr(ec, "SSL_CTX"):
            ec.SSL_CTX = ssl.create_default_context(cafile=cafile)
        elif hasattr(ec, "_SSL_CTX"):
            ec._SSL_CTX = ssl.create_default_context(cafile=cafile)
    except Exception:  # noqa: BLE001
        log.exception("could not install SSL_CERT_FILE into edge-tts")


def decode_mp3(data: bytes) -> np.ndarray:
    """MP3 字节 → 16 kHz int16 单声道。"""
    import soundfile as sf

    x, sr = sf.read(io.BytesIO(data), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SAMPLE_RATE:
        x = resample(x, sr, SAMPLE_RATE)
    return to_int16(x)


async def _audio_packets(stream: AsyncIterator[dict], first_timeout: float | None) -> AsyncIterator[bytes]:
    """首个音频包到达前为重试预留时间。元数据不能解除首包超时，长句后续仍用整句预算。"""
    packets = (item["data"] async for item in stream if item["type"] == "audio" and item["data"])
    if first_timeout is not None:
        first = await asyncio.wait_for(anext(packets, None), first_timeout)
        if first is None:
            return
        yield first
    async for packet in packets:
        yield packet


class EdgeTTS:
    def __init__(
        self,
        voice: str = "zh-HK-HiuMaanNeural",
        *,
        rate: str = "+0%",
        pitch: str = "+0Hz",
        cache_dir: str | Path | None = None,
        timeout: float = 10.0,
        retries: int = 2,
    ):
        self.voice, self.rate, self.pitch = voice, rate, pitch
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.timeout = timeout
        self.retries = retries
        self.last_fetch_seconds = 0.0
        self._prepared: tuple[str, Future[np.ndarray | None]] | None = None

    def _cache_path(self, text: str) -> Path | None:
        if self.cache_dir is None:
            return None
        key = hashlib.sha1(f"{self.voice}|{self.rate}|{self.pitch}|{text}".encode()).hexdigest()
        return self.cache_dir / f"{key}.wav"

    def synthesize(self, text: str) -> np.ndarray:
        return asyncio.run(self.synthesize_async(text))

    def prepare_clock(self, text: str) -> None:
        """由 worker 在本轮起声时触发。单条内存缓存，不写盘，不定时轮询。"""
        if self._prepared and (self._prepared[0] == text or not self._prepared[1].done()):
            return
        future: Future[np.ndarray | None] = Future()
        self._prepared = text, future

        def prepare() -> None:
            try:
                pcm = asyncio.run(asyncio.wait_for(self._fetch(text, None), min(6, self.timeout)))
            except Exception as exc:
                log.debug("clock prewarm failed: %s", type(exc).__name__)
                pcm = None
            future.set_result(pcm)

        try:
            threading.Thread(target=prepare, name="tts-clock", daemon=True).start()
        except RuntimeError:
            future.set_result(None)

    async def synthesize_async(
        self, text: str, *, cache: bool = True, on_audio: AudioCallback | None = None
    ) -> np.ndarray:
        """可取消合成。on_audio 按序收到整句 PCM；Live 随机回复只读缓存，不保留整段对话。"""
        text = text.strip()
        if not text:
            return np.zeros(0, dtype=np.int16)
        path = self._cache_path(text)
        if path is not None and path.exists():
            self.last_fetch_seconds = 0.0
            pcm = read_wav(path)
            if on_audio is not None:
                on_audio(pcm)
            return pcm
        prepared = self._prepared
        if prepared and prepared[0] == text:
            # 以动作执行时的完整播报文字为准，跨分钟或现场规则改写后不能用旧答案。
            pcm = await asyncio.shield(asyncio.wrap_future(prepared[1]))
            if pcm is not None:
                self.last_fetch_seconds = 0.0
                if on_audio is not None:
                    on_audio(pcm)
                return pcm
        t0 = time.perf_counter()
        pcm = await asyncio.wait_for(self._fetch(text, on_audio), self.timeout)
        self.last_fetch_seconds = time.perf_counter() - t0
        if cache and path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
                tmp = Path(f.name)
            try:
                with wave.open(str(tmp), "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(SAMPLE_RATE)
                    w.writeframes(pcm.tobytes())
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
        return pcm

    async def _fetch(self, text: str, on_audio: AudioCallback | None) -> np.ndarray:
        try:
            import edge_tts
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("edge-tts not installed: pip install 'catman-io[tts]'") from e
        _setup_ssl()
        err: Exception | None = None
        for attempt in range(self.retries + 1):
            sent = 0
            try:
                c = edge_tts.Communicate(
                    text,
                    self.voice,
                    rate=self.rate,
                    pitch=self.pitch,
                    proxy=websocket_proxy("speech.platform.bing.com"),
                    connect_timeout=max(1, int(self.timeout)),
                    receive_timeout=max(1, int(self.timeout)),
                    max_retries=0,
                )
                data = bytearray()
                # 48 kbps 的前 0.6 秒，随后每翻倍解一次，累计解码量与句长成正比。
                threshold = 3600
                first_timeout = self.timeout / 2 if on_audio and not attempt and self.retries else None
                async for packet in _audio_packets(c.stream(), first_timeout):
                    data.extend(packet)
                    if on_audio is None or len(data) < threshold:
                        continue
                    threshold = len(data) * 2
                    try:
                        prefix = await asyncio.to_thread(decode_mp3, bytes(data))
                    except (RuntimeError, ValueError):  # 当前解码器不接受不完整 MP3，等下一块
                        continue
                    # 留下最后 32 ms，避开不完整的 MP3 帧和重采样器右侧补零的影响。
                    end = len(prefix) - 512
                    if end > sent:
                        chunk = prefix[sent:end]
                        sent = end
                        on_audio(chunk)
                if not data:
                    raise RuntimeError("edge-tts returned no audio")
                pcm = await asyncio.to_thread(decode_mp3, bytes(data))
                if on_audio is not None and len(pcm) > sent:
                    tail = pcm[sent:]
                    sent = len(pcm)
                    on_audio(tail)
                return pcm
            except Exception as e:  # noqa: BLE001
                err = e
                log.warning("edge-tts attempt %d failed: %s", attempt + 1, type(e).__name__)
                if sent:
                    break  # 已经出声，不能从头重播
        raise RuntimeError(f"edge-tts failed ({type(err).__name__})") from None

    def prewarm(self, texts: Iterable[str]) -> int:
        """把固定短语合成进缓存（启动时后台调用）。返回新合成的条数。"""
        n = 0
        for t in texts:
            path = self._cache_path(t)
            if path is not None and path.exists():
                continue
            try:
                self.synthesize(t)
                n += 1
            except Exception as e:  # noqa: BLE001
                log.warning("prewarm failed for %r: %s", t, e)
        return n
