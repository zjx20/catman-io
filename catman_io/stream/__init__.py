"""实时语音。gemini 负责传输，session 负责回合与打断，tools 对接本机动作和教学策略。"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class AudioStreamer(Protocol):
    def start(self) -> None: ...

    def send(self, frame: np.ndarray) -> None:
        """推送一帧 16 kHz int16。"""

    def stop(self) -> None: ...
