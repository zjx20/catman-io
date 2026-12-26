"""受限容器的入口。密钥只从 SSH 标准输入读，不出现在 Docker 参数、配置或文件里。"""

from __future__ import annotations

import os
import resource
import signal
import sys
import threading
from pathlib import Path

from catman_io.cli import main
from catman_io.config import Config
from catman_io.journal import build_record
from catman_io.pipeline import build_pipeline

CONFIG = "/live/config.yaml"


def stop_on_disconnect() -> None:
    """控制管道关闭时停止 demo。即使 SSH 客户端已退出，容器也不应一直驻留。"""
    while os.read(sys.stdin.fileno(), 128):
        pass
    os.kill(os.getpid(), signal.SIGINT)


def memory(label: str) -> None:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"{label} RSS peak={peak:.1f} MiB")


def expected_actions(path: str, record: dict) -> bool:
    """服务端正常返回也可能判错语种，样本按实际工具记录验收。"""
    actions = [item["name"] for item in record.get("live_tools", []) if item.get("ok")]
    sample = Path(path).stem
    if sample in ("wake-y", "wake-y5"):
        return actions == ["timer.set"] and record.get("slots", {}).get("duration") == 300
    if sample == "wake-m":
        return not actions and bool(record.get("reply_text"))
    if sample == "wake-y4":
        return sorted(actions) == ["date.today", "time.now"]
    return True


def check_wav(path: str) -> int:
    cfg = Config.load(CONFIG)
    cfg.live.memory.enabled = False  # 固定测试录音不查询或写入日常的对话记录
    cfg.dialog.followup_seconds = cfg.dialog.followup_question_seconds = 0
    cfg.dialog.earcons = False
    ok = False

    def turn_done(turn, status):
        nonlocal ok
        record = build_record(turn, status)
        print(
            {
                k: record[k]
                for k in (
                    "status",
                    "asr_backend",
                    "live_connect_ms",
                    "text",
                    "intent",
                    "slots",
                    "action_ok",
                    "live_blocked",
                    "live_tools",
                    "reply_text",
                    "lat_live_ms",
                    "lat_first_audio_ms",
                    "live_retry_seconds",
                    "error",
                )
                if k in record
            }
        )
        ok = status == "ok" and not record.get("error") and expected_actions(path, record)
        print("Sample check:", "passed" if ok else "failed")

    pipe = build_pipeline(
        cfg, input_wav=path, realtime=True, output_wav="/runtime/live-reply.wav", on_turn=turn_done
    )
    memory("ready")
    pipe.run()
    memory("shutdown")
    print("Local ASR loaded:", pipe.asr is not None, "turns:", pipe.turns_done)
    events = Path("/sys/fs/cgroup/memory.events")
    if events.exists():
        print(events.read_text())
    return 0 if ok else 1


if __name__ == "__main__":
    key = sys.stdin.readline(4096).strip()
    if not key:
        sys.exit("Expected raw Gemini API key on stdin")
    os.environ["GEMINI_API_KEY"] = key
    del key
    if sys.argv[1] == "webdemo":
        threading.Thread(target=stop_on_disconnect, daemon=True).start()
        sys.exit(main(["webdemo", "-c", CONFIG, "--host", "127.0.0.1", "--port", "18765"]))
    sys.exit(check_wav(sys.argv[2]))
