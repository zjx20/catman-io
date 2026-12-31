"""Pokka Full Q8 与 ko-f 的固定版本清单。构建时下载，运行时只校验本地文件。"""

from __future__ import annotations

import hashlib
from pathlib import Path

MODEL = "pokka-1.1-q8"
LANGUAGE = "yue"
VOICE = "ko-f"
REVISION = "1d01f1defb43f71f35869675f0dd00be3a366ed1"
_FILES = {
    "assets/LICENSES.md": "d5898d84283c4c819a9fd378bc82f52bda6e7d1181421c2a082b26755b1969c5",
    "assets/READINGS-LICENSES.txt": "8b7ba498bd23943bc21c371ff73086cb40c43b8261a3012d3488975e7a368b53",
    "assets/en_gb.json.gz": "d428710d59953a0025471750112ba8c60f2e9c355d6127cc3341d49097242a55",
    "assets/en_pos.bin.gz": "bc01b62dbef62ebc5620f0b43671598dd4b2543bba663fc7e4ff4c46a21f5327",
    "assets/en_us.json.gz": "321b89f9cb51f374bee52c06d29a12af8bace6319266568d37c61185163f99b0",
    "assets/fr_ipa.json.gz": "48d90776a0cbcf27e947a4a48f24c73117ae3a2aba37d53ea1568740a9e3dae9",
    "assets/ru_stress.json.gz": "c90d5eb5144d828b1ba92b423ead39d18c765eef3060e3345f5afb5688539901",
    "assets/zh_phrases.json.gz": "b96fcd897a3e9c58260b51afbac017f6c9994fb1e1851205fc45f6a199a97837",
    "config.json": "183e9f4f1f28b9685738e921cbb7b7d7678fb9758fb85e503b3e94f42cc7807d",
    "frontend-pin.json": "a3079a793bba5eaf3c02d3e2b0283503d0d7a0dc83861bd37286e7e7d1cd40b1",
    "model.safetensors": "6283fb01fecf1e36088b493928cdfebee317fa2e717dec37798f9823c4264e90",
    "tokenizer-v5.json": "631b948cc618319785a833f1d210b2d4c4278e7a2690cc0d559578e771036b46",
    "voices/ATTRIBUTION.md": "17b1ce618419fe2aa438b66138e4d65997b3bfd3c0bc01f5ea571c72f81e836a",
    "voices/presets/ko-f.safetensors": "92e967f29a475d6794d9d37f1828f2fa189dc04b0da66957182defb7d3fd5459",
    "voices/voices.json": "615dabde306764eafbd84afba8a6a74f51e4f7ad661e0b83fb7453d7155beb7d",
}


def _verify(path: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"{path.name} checksum mismatch, expected {MODEL}")


def verify_model(root: Path) -> None:
    for name, digest in _FILES.items():
        _verify(root / name, digest)


def download(root: Path) -> None:
    """只下载推理所需文件和署名。构建中断后可复用已验证的部分。"""
    import shutil
    import time
    from urllib.request import urlopen

    for name, digest in _FILES.items():
        dest = root / name
        if dest.exists():
            _verify(dest, digest)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/bgub/pokka/resolve/{REVISION}/pokka-q8/{name}"
        tmp = dest.with_suffix(".part")
        try:
            for attempt in range(3):
                try:
                    with urlopen(url, timeout=120) as src, tmp.open("wb") as f:
                        shutil.copyfileobj(src, f, length=1024 * 1024)
                    _verify(tmp, digest)
                    tmp.replace(dest)
                    break
                except (OSError, ValueError):
                    if attempt == 2:
                        raise
                    time.sleep(2**attempt)
        finally:
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download the pinned Pokka CPU model")
    parser.add_argument("directory", type=Path)
    download(parser.parse_args().directory)
