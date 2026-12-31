# syntax=docker/dockerfile:1.7
# Pokka 的原生轮子需要 Python 3.12+。与设备端的 openWakeWord 环境完全隔离。
FROM docker.io/library/python:3.13-slim-bookworm AS weights
COPY catman_io/tts/pokka_model.py /build/pokka_model.py
RUN python /build/pokka_model.py /model

FROM docker.io/library/python:3.13-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
WORKDIR /app
COPY deploy/pokka/requirements.txt .
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt \
    && python -c "import aiohttp, numpy, pokka, soxr"
COPY --from=weights /model/ /model/
COPY catman_io/__init__.py catman_io/voice_protocol.py catman_io/
COPY catman_io/audio/__init__.py catman_io/audio/frames.py catman_io/audio/
COPY catman_io/asr/__init__.py catman_io/asr/cpu.py catman_io/asr/
COPY catman_io/tts/__init__.py catman_io/tts/pokka_model.py catman_io/tts/pokka.py \
     catman_io/tts/protocol.py catman_io/tts/server.py catman_io/tts/
COPY deploy/pokka/probe.py .
USER 65532:65532
EXPOSE 8768
HEALTHCHECK --interval=30s --timeout=4s --start-period=20s --retries=3 \
    CMD ["python", "-c", "from urllib.request import ProxyHandler, build_opener; build_opener(ProxyHandler({})).open('http://127.0.0.1:8768/healthz', timeout=3).close()"]
ENTRYPOINT ["python", "-m", "catman_io.tts.server", "--host", "0.0.0.0", "--model-dir", "/model"]
