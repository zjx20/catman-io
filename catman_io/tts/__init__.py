"""粤语语音合成（TTS）与念稿前的文本处理。

- :class:`EdgeTTS`（``edge.py``）：edge-tts 的 zh-HK 音色，联网、免费；按句合成、缓存固定短语。
- :class:`RemoteTTS`（``remote.py``）：通过 Voice v1 长连接接收分块 PCM。
- :func:`clean_for_speech`：把 markdown / 链接 / emoji 去掉、限长，并改写唤醒词避免自己把自己叫醒。
- :func:`split_sentences`：按句切开给 TTS，第一句到了就能开口。
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable
from importlib.util import find_spec
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np

if TYPE_CHECKING:
    from catman_io.config import Config
    from catman_io.voice import VoiceDiscovery

SENTENCE_END = "。！？!?；;\n"
SOFT_BREAK = "，,、：:"
WAKE_PHRASES = ("小貓人", "小猫人")
WAKE_REPLACEMENT = "貓人"

_CODE_BLOCK = re.compile(r"```.*?```", re.S)
_INLINE_CODE = re.compile(r"`([^`\n]*)`")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_URL = re.compile(r"https?://\S+|www\.\S+")
_EMOJI = re.compile(
    "[\U0001f000-\U0001faff☀-➿⬀-⯿️‍⌀-⏿←-⇿■-◿]"
)
_MD_LINE = re.compile(r"^\s*(?:#{1,6}\s*|>\s?|[-*+]\s+|\d+[.)]\s+)", re.M)
_MD_RULE = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,})\s*$", re.M)
_EMPHASIS = re.compile(r"\*\*|__|(?<!\w)[*_](?=\S)|(?<=\S)[*_](?!\w)")


class Synthesizer(Protocol):
    def synthesize(self, text: str) -> np.ndarray:
        """文本 → 16 kHz int16 单声道 PCM。"""


@runtime_checkable
class StreamingSynthesizer(Synthesizer, Protocol):
    """可预连、打断的流式后端。帧线程只管理生命周期，worker 逐句提交。"""

    def start(self) -> None: ...
    def cancel(self) -> None: ...
    def close(self) -> None: ...
    def synthesize(
        self,
        text: str,
        *,
        on_audio: Callable[[np.ndarray], None] | None = None,
        cancelled: threading.Event | None = None,
    ) -> np.ndarray: ...


def clean_for_speech(text: str, *, max_chars: int = 300) -> str:
    t = _CODE_BLOCK.sub("（略過一段代碼）", text)
    t = _INLINE_CODE.sub(r"\1", t)
    t = _LINK.sub(r"\1", t)
    t = _URL.sub("一個連結", t)
    t = _MD_RULE.sub("", t)
    t = _MD_LINE.sub("", t)
    t = _EMPHASIS.sub("", t)
    t = t.replace("|", "，")
    t = _EMOJI.sub("", t)
    for w in WAKE_PHRASES:
        t = t.replace(w, WAKE_REPLACEMENT)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\s*\n\s*", "\n", t).strip()
    if len(t) > max_chars:
        cut = max((t.rfind(ch, 0, max_chars) for ch in SENTENCE_END), default=-1)
        t = t[: cut + 1] if cut > max_chars // 2 else t[:max_chars]
        t = t.rstrip() + "……"
    return t


def split_sentences(text: str, *, max_len: int = 60) -> list[str]:
    """按句号 / 问号 / 感叹号 / 换行切；太长的句子在逗号处再切。标点留在句尾。"""
    out: list[str] = []
    buf: list[str] = []
    for ch in text:
        buf.append(ch)
        if ch in SENTENCE_END or (ch in SOFT_BREAK and len(buf) >= max_len):
            _flush(buf, out)
    _flush(buf, out)
    return out


def _flush(buf: list[str], out: list[str]) -> None:
    s = "".join(buf).strip()
    buf.clear()
    if s and re.search(r"\w", s):
        out.append(s)


def create_synthesizer(cfg: Config, *, directory: VoiceDiscovery | None = None) -> Synthesizer | None:
    if cfg.tts.backend == "none":
        return None
    if cfg.tts.backend == "remote":
        from catman_io.voice import VoiceDiscovery

        from .remote import RemoteTTS

        if directory is None and cfg.voice.discovery_url:
            directory = VoiceDiscovery(cfg.voice)
        fallback = _edge(cfg, fallback=True) if cfg.tts.remote.fallback_to_edge else None
        return RemoteTTS(cfg.tts, directory=directory, fallback=fallback)
    if cfg.tts.backend != "edge":
        raise ValueError(f"unknown tts backend {cfg.tts.backend!r}")
    return _edge(cfg)


def _edge(cfg: Config, *, fallback: bool = False):
    if any(find_spec(name) is None for name in ("edge_tts", "soundfile", "scipy")):
        raise RuntimeError("missing Edge TTS dependencies: pip install 'catman-io[tts]'")
    from .edge import EdgeTTS

    return EdgeTTS(
        cfg.tts.voice,
        rate=cfg.tts.rate,
        pitch=cfg.tts.pitch,
        cache_dir=None if fallback else cfg.tts_cache_dir,
        retries=0 if fallback else 2,
        timeout=cfg.tts.timeout,
    )


__all__ = ["StreamingSynthesizer", "Synthesizer", "clean_for_speech", "create_synthesizer", "split_sentences"]
