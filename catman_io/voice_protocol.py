"""Voice v1 的传输限制和凭据格式。服务镜像只依赖标准库。"""

from __future__ import annotations

import os
import re
from pathlib import Path

CHUNK_BYTES = 64 * 1024
HEARTBEAT_SECONDS = 25.0
MODEL_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}")


def read_token(name: str) -> str:
    """只读指定环境变量或对应的 *_FILE，错误中不包含密钥和路径。"""
    value = os.environ.get(name, "")
    file = os.environ.get(name + "_FILE")
    if not value and file:
        try:
            value = Path(file).read_text(encoding="ascii").strip()
        except (OSError, ValueError):
            raise ValueError(f"cannot read {name}_FILE") from None
    if not 16 <= len(value) <= 256 or not all("!" <= c <= "~" for c in value):
        raise ValueError(f"set {name} or {name}_FILE to a 16-256 character ASCII token without spaces")
    return value
