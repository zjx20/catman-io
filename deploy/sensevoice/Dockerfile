# syntax=docker/dockerfile:1.7
# 下载固定版本，只把模型和词表复制到运行镜像。
FROM docker.io/library/python:3.11-slim-bookworm AS weights
ADD --checksum=sha256:7d1efa2138a65b0b488df37f8b89e3d91a60676e416f515b952358d83dfd347e \
    https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2 /tmp/sv.tar.bz2
ADD --checksum=sha256:53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b \
    https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx /model/campplus.onnx
WORKDIR /model
RUN python - <<'PY'
import shutil
import tarfile

prefix = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/"
with tarfile.open("/tmp/sv.tar.bz2", "r|bz2") as archive:
    for entry in archive:
        if entry.name in (prefix + "model.int8.onnx", prefix + "tokens.txt") and entry.isfile():
            with archive.extractfile(entry) as src, open(entry.name[len(prefix):], "wb") as dst:
                shutil.copyfileobj(src, dst)
PY

FROM docker.io/library/python:3.11-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1
WORKDIR /app
COPY deploy/sensevoice/requirements.txt .
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt \
    && python -c "import aiohttp, numpy, sherpa_onnx"
COPY --from=weights --chmod=644 /model/* /model/
COPY catman_io/__init__.py catman_io/voice_protocol.py catman_io/
COPY catman_io/audio/__init__.py catman_io/audio/frames.py catman_io/audio/
COPY catman_io/voiceprint/__init__.py catman_io/voiceprint/protocol.py \
     catman_io/voiceprint/server.py catman_io/voiceprint/
COPY catman_io/asr/__init__.py catman_io/asr/cpu.py catman_io/asr/protocol.py \
     catman_io/asr/server.py catman_io/asr/sherpa.py catman_io/asr/
USER 65532:65532
EXPOSE 8767
HEALTHCHECK --interval=30s --timeout=4s --start-period=12s --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8767/healthz', timeout=3).close()"]
ENTRYPOINT ["python", "-m", "catman_io.asr.server", "--host", "0.0.0.0", "--model-dir", "/model"]
