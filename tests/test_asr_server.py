"""真实 HTTP / WebSocket，测试进程只加载替身识别器。"""

import asyncio
import io
import sys
import threading
from unittest.mock import Mock

import aiohttp
import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer

from catman_io.asr import Transcript, cpu, server, sherpa
from catman_io.asr.protocol import CHUNK_BYTES, MAX_SAMPLES, MIN_SAMPLES, MODEL
from catman_io.asr.server import make_app, verify_model

TOKEN = "local-test-asr-only"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
AUDIO = np.arange(MIN_SAMPLES, dtype="<i2").tobytes()


class Model:
    def __init__(self, language="yue"):
        self.audio = []
        self.language = language
        self.started = threading.Event()
        self.release = threading.Event()
        self.release.set()

    def transcribe(self, audio):
        self.audio.append(audio.copy())
        self.started.set()
        assert self.release.wait(5)
        return Transcript(f"句子{len(self.audio)}", language=self.language, elapsed=0.05)


def test_http_contract_auth_and_limits():
    async def run():
        model = Model(language="auto")
        async with TestClient(TestServer(make_app(model, TOKEN))) as client:
            assert await (await client.get("/healthz")).json() == {"status": "ok", "model": MODEL}
            path = "/v1/asr"
            assert (await client.post(path, data=AUDIO)).status == 401
            with pytest.raises(aiohttp.WSServerHandshakeError, match="401"):
                await client.ws_connect(path, headers={"Authorization": "Bearer no"})
            for data, expected in [
                ("invalid", 415),
                (b"", 400),
                (AUDIO[:-2], 400),
                (AUDIO + b"x", 400),
                (io.BytesIO(bytes(MAX_SAMPLES * 2 + 2)), 413),
            ]:
                assert (await client.post(path, data=data, headers=AUTH)).status == expected
            assert not model.audio
            reply = await client.post(path, data=AUDIO, headers=AUTH)
            assert reply.status == 200
            assert await reply.json() == {
                "op": "result",
                "text": "句子1",
                "language": "unknown",
                "model": MODEL,
                "inference_ms": 50.0,
                "samples": MIN_SAMPLES,
            }
            assert np.array_equal(model.audio[0], np.arange(MIN_SAMPLES))
            response = await client.post(path, data=io.BytesIO(bytes(MAX_SAMPLES * 2)), headers=AUTH)
            assert response.status == 200
            silence = await response.json()
            assert silence["text"] == "" and silence["language"] == "unknown" and len(model.audio) == 1
            model.transcribe = lambda audio: Transcript("。", language="zh")
            punctuation = await (await client.post(path, data=AUDIO, headers=AUTH)).json()
            assert punctuation["text"] == "" and punctuation["language"] == "unknown"

    asyncio.run(run())


def test_ws_cumulative_snapshots_and_admission():
    async def run():
        model = Model()
        async with TestClient(TestServer(make_app(model, TOKEN, max_clients=1))) as client:
            async with client.ws_connect("/v1/asr", headers=AUTH) as ws:
                assert (await client.post("/v1/asr", data=AUDIO, headers=AUTH)).status == 503
                assert (await client.get("/healthz")).status == 200
                for i in range(1, 5):
                    await ws.send_bytes(AUDIO)
                    await ws.send_json({"op": "recognize", "samples": MIN_SAMPLES * i})
                    response = await ws.receive_json()
                    if i <= 3:
                        assert response["samples"] == MIN_SAMPLES * i
                        assert response["text"] == f"句子{i}"
                        assert model.audio[-1].tobytes() == AUDIO * i
                    else:
                        assert response == {"error": "invalid_request"}
                assert len(model.audio) == 3

    asyncio.run(run())


def test_reset_reuses_socket_and_restarts_all_utterance_limits():
    async def run():
        model = Model()
        async with TestClient(TestServer(make_app(model, TOKEN))) as client:
            async with client.ws_connect("/v1/asr", headers=AUTH) as ws:
                for value in (1, 2):
                    # 每句用完三次识别及 65 秒额度，第二句也应从零开始计数。
                    pcm = np.full(MAX_SAMPLES, value, dtype="<i2").tobytes()
                    offset = 0
                    for samples in (MIN_SAMPLES, MIN_SAMPLES * 2, MAX_SAMPLES):
                        while offset < samples * 2:
                            end = min(offset + CHUNK_BYTES, samples * 2)
                            await ws.send_bytes(pcm[offset:end])
                            offset = end
                        await ws.send_json({"op": "recognize", "samples": samples})
                        assert (await ws.receive_json())["samples"] == samples
                        assert model.audio[-1].tobytes() == pcm[:offset]
                    await ws.send_json({"op": "reset"})
                    assert await ws.receive_json() == {"op": "ready"}
                assert len(model.audio) == 6
                await ws.send_json({"op": "recognize", "samples": MAX_SAMPLES})
                assert await ws.receive_json() == {"error": "invalid_request"}

    asyncio.run(run())


def test_ws_idle_ping_pong_and_shutdown(monkeypatch):
    monkeypatch.setattr(server, "HEARTBEAT_SECONDS", 0.15)

    async def run():
        model = Model()
        app = make_app(model, TOKEN)
        async with TestClient(TestServer(app)) as client:
            async with client.ws_connect("/v1/asr", headers=AUTH, autoping=False) as ws:
                for _ in range(2):
                    ping = await ws.receive(timeout=1)
                    assert ping.type == aiohttp.WSMsgType.PING and not model.audio
                    await ws.pong(ping.data)
                # 旧客户端可直接发第一句，服务端不能主动插入 ready。
                await ws.send_bytes(AUDIO)
                await ws.send_json({"op": "recognize", "samples": MIN_SAMPLES})
                assert (await ws.receive_json())["samples"] == MIN_SAMPLES
                shutdown = asyncio.create_task(app.shutdown())
                msg = await ws.receive(timeout=1)
                assert msg.type == aiohttp.WSMsgType.CLOSE and msg.data == aiohttp.WSCloseCode.GOING_AWAY
                await shutdown

    asyncio.run(run())


def test_ws_cancel_during_upgrade_releases_slot(monkeypatch, caplog):
    async def interrupted(ws, request):
        raise ConnectionResetError("transport closed during upgrade")

    monkeypatch.setattr(server.web.WebSocketResponse, "prepare", interrupted)

    async def run():
        async with TestClient(TestServer(make_app(Model(), TOKEN, max_clients=1))) as client:
            with pytest.raises(aiohttp.WSServerHandshakeError, match="503"):
                await client.ws_connect("/v1/asr", headers=AUTH)
            assert (await client.post("/v1/asr", data=AUDIO, headers=AUTH)).status == 200
            assert "transport closed during upgrade" not in caplog.text

    asyncio.run(run())


def test_ws_missing_pong_releases_slot(monkeypatch):
    monkeypatch.setattr(server, "HEARTBEAT_SECONDS", 0.1)

    async def run():
        async with TestClient(TestServer(make_app(Model(), TOKEN, max_clients=1))) as client:
            async with client.ws_connect("/v1/asr", headers=AUTH, autoping=False) as ws:
                assert (await ws.receive(timeout=1)).type == aiohttp.WSMsgType.PING
                assert (await ws.receive(timeout=1)).type in (
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.CLOSED,
                )
            assert (await client.post("/v1/asr", data=AUDIO, headers=AUTH)).status == 200

    asyncio.run(run())


def test_ws_rejects_invalid_frames_and_repeated_or_wrong_offsets():
    async def run():
        model = Model()
        async with TestClient(TestServer(make_app(model, TOKEN))) as client:
            for data, cmd in [
                (b"x", None),
                (AUDIO, "{"),
                (AUDIO, '{"op":"recognize","samples":123}'),
                (AUDIO, '{"op":"recognize","samples":1280.0}'),
                (AUDIO, '{"op":"reset","samples":1280}'),
            ]:
                async with client.ws_connect("/v1/asr", headers=AUTH) as ws:
                    await ws.send_bytes(data)
                    if cmd:
                        await ws.send_str(cmd)
                    assert "error" in await ws.receive_json()
            async with client.ws_connect("/v1/asr", headers=AUTH) as ws:
                for _ in range(MAX_SAMPLES * 2 // CHUNK_BYTES + 1):
                    await ws.send_bytes(bytes(CHUNK_BYTES))
                assert await ws.receive_json() == {"error": "too_long"}
            assert not model.audio
            async with client.ws_connect("/v1/asr", headers=AUTH) as ws:
                await ws.send_bytes(AUDIO)
                cmd = {"op": "recognize", "samples": MIN_SAMPLES}
                await ws.send_json(cmd)
                assert (await ws.receive_json())["language"] == "yue"
                await ws.send_json(cmd)
                assert (await ws.receive_json())["error"] == "invalid_request"
            assert len(model.audio) == 1

    asyncio.run(run())


def test_wrong_weights_never_start(tmp_path):
    (tmp_path / "model.int8.onnx").write_bytes(b"wrong model")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_model(tmp_path)


def test_cpu_quota_v2_nested_limits_and_unlimited(tmp_path):
    root = tmp_path / "cgroup"
    membership = tmp_path / "cgroup.txt"
    child = root / "services" / "asr"
    child.mkdir(parents=True)
    membership.write_text("0::/services/asr\n")
    (root / "cpu.max").write_text("max 100000\n")
    (root / "cpu").mkdir()
    (root / "cpu" / "cpu.max").write_text("100000 100000\n")  # 无关的 v2 兄弟组
    assert cpu._quota_cpus(root, membership) is None
    (child / "cpu.max").write_text("400000 100000\n")
    assert cpu._quota_cpus(root, membership) == 4
    (child.parent / "cpu.max").write_text("150000 100000\n")
    assert cpu._quota_cpus(root, membership) == 2
    (root / "cpu.max").write_text("25000 100000\n")
    assert cpu._quota_cpus(root, membership) == 1


def test_cpu_quota_v1_and_invalid_files(tmp_path):
    membership = tmp_path / "cgroup.txt"
    membership.write_text("3:memory:/other\n2:cpu,cpuacct:/docker/worker\n")
    child = tmp_path / "cpu,cpuacct" / "docker" / "worker"
    child.mkdir(parents=True)
    (child / "cpu.cfs_quota_us").write_text("300000")
    for period in ("0", "invalid", "100000"):
        (child / "cpu.cfs_period_us").write_text(period)
        assert cpu._quota_cpus(tmp_path, membership) == (3 if period == "100000" else None)
    (child / "cpu.cfs_quota_us").write_text("-1")
    assert cpu._quota_cpus(tmp_path, membership) is None


def test_auto_threads_uses_affinity_quota_and_safe_fallback(monkeypatch):
    monkeypatch.setattr(cpu.os, "sched_getaffinity", lambda pid: {2, 4, 6}, raising=False)
    monkeypatch.setattr(cpu, "_quota_cpus", lambda *_: 8)
    assert cpu.resolve_threads("auto") == 3
    monkeypatch.setattr(cpu, "_quota_cpus", lambda *_: 2)
    assert cpu.resolve_threads("auto") == 2
    assert cpu.resolve_threads("4") == 4
    monkeypatch.delattr(cpu.os, "sched_getaffinity")
    monkeypatch.setattr(cpu, "_quota_cpus", lambda *_: None)
    monkeypatch.setattr(cpu.os, "cpu_count", lambda: 12)
    assert cpu.resolve_threads("auto") == 12
    monkeypatch.setattr(cpu.os, "cpu_count", lambda: None)
    assert cpu.resolve_threads("auto") == 1


@pytest.mark.parametrize("bad", ["", "0", "-1", "1.5", "all"])
def test_threads_rejects_invalid_values(bad):
    with pytest.raises(ValueError, match="positive integer"):
        cpu.resolve_threads(bad)


@pytest.mark.parametrize(
    "env,cli,expected",
    [(None, [], 6), ("2", [], 2), ("auto", ["--threads", "1"], 1), ("1", ["--threads", "auto"], 6)],
)
def test_threads_reach_model(monkeypatch, tmp_path, caplog, env, cli, expected):
    monkeypatch.delenv("ASR_THREADS", raising=False)
    if env is not None:
        monkeypatch.setenv("ASR_THREADS", env)
    monkeypatch.setattr(sys, "argv", ["server", "--model-dir", str(tmp_path), *cli])
    monkeypatch.setattr(cpu.os, "sched_getaffinity", lambda pid: set(range(6)), raising=False)
    monkeypatch.setattr(cpu, "_quota_cpus", lambda *_: None)
    monkeypatch.setattr(server, "read_token", lambda: TOKEN)
    monkeypatch.setattr(server, "verify_model", lambda path: None)
    monkeypatch.setattr(server, "make_app", Mock())
    monkeypatch.setattr(server.web, "run_app", Mock())
    constructor = Mock()
    monkeypatch.setattr(sherpa, "SherpaRecognizer", constructor)
    with caplog.at_level("INFO", logger=server.__name__):
        server.main()
    constructor.assert_called_once_with(tmp_path, language="auto", threads=expected, use_itn=True)
    assert f"inference threads={expected} " in caplog.text
