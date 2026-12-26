"""连接已经部署到 USB 的 Live 试用版。只用本机 Python 标准库和 SSH，不复制密钥。"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def port(value: str) -> int:
    n = int(value)
    if not 0 < n < 65536:
        raise argparse.ArgumentTypeError("invalid port")
    return n


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", help="已部署小主机的 SSH 地址，例如 root@hostname")
    parser.add_argument("--port", type=port, default=8765, help="本机网页端口")
    parser.add_argument("--proxy-port", type=port, default=8001, help="本机 HTTP 代理端口")
    samples = {"yue": "y5", "short": "y", "mandarin": "m", "compound": "y4"}
    parser.add_argument("--sample", choices=samples, help="只跑一次 USB 上的粤语、短句、普通话或复合指令样本")
    args = parser.parse_args()
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        path = Path(os.getenv("GEMINI_API_KEY_FILE", "gemini-aistudio-apikey.txt"))
        try:
            key = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError):
            sys.exit("Cannot read Gemini key. Set GEMINI_API_KEY_FILE to the raw key file.")
    key = key.strip()
    if (
        not key
        or not key.isascii()
        or not key.isprintable()
        or " " in key
        or key.startswith("GEMINI_API_KEY=")
    ):
        sys.exit("Invalid Gemini API key file. Expected one raw key.")

    # 两个方向都只绑定回环地址，避免把代理或可执行动作的 demo 开放给整个局域网。
    command = [
        "ssh",
        "-T",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "BatchMode=yes",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=2",
        "-R",
        f"127.0.0.1:18801:127.0.0.1:{args.proxy_port}",
    ]
    if args.sample:
        mode = f"wav /live/wake-{samples[args.sample]}.wav"
    else:
        mode = "webdemo"
        command.extend(["-L", f"127.0.0.1:{args.port}:127.0.0.1:18765"])
    command.extend(["--", args.host, f"cd /mnt/usb/catman-io && exec ./live/run {mode}"])
    env = os.environ.copy()
    env.pop("GEMINI_API_KEY", None)
    env.pop("GEMINI_API_KEY_FILE", None)
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, start_new_session=True
    ) as proc:
        assert proc.stdin is not None and proc.stdout is not None
        try:
            proc.stdin.write(key.encode("ascii") + b"\n")
            proc.stdin.flush()
            del key
            for line in proc.stdout:
                if line.startswith(b"webdemo: open "):
                    print(f"Open http://127.0.0.1:{args.port}/dialog. Ctrl+C to stop.", flush=True)
                else:
                    print(line.decode("utf-8", "replace").rstrip(), flush=True)
            return proc.wait()
        except KeyboardInterrupt:
            # 输入关闭，容器主动结束，再释放 SSH 隧道。
            proc.stdin.close()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.terminate()
            return 130


if __name__ == "__main__":
    raise SystemExit(main())
