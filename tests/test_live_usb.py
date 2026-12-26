"""USB 客户端不实际登录主机，也不读取工作区的密钥。"""

import io
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from scripts import live_usb


@pytest.mark.parametrize("sample", [None, "compound"])
def test_usb_key_only_on_stdin(tmp_path, monkeypatch, capsys, sample):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "gemini-aistudio-apikey.txt"
    path.write_text("\ufefffake-key-from-file\r\n", encoding="utf-8")
    monkeypatch.delenv("GEMINI_API_KEY_FILE", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    argv = ["live_usb.py", "user@host", "--port", "8888", "--proxy-port", "8999"]
    if sample:
        monkeypatch.setenv("GEMINI_API_KEY", "fake-key-from-env")
        argv.extend(["--sample", sample])
    monkeypatch.setattr(sys, "argv", argv)
    proc = SimpleNamespace(
        stdin=io.BytesIO(), stdout=[] if sample else [b"webdemo: open internal\n"], wait=lambda: 0
    )

    def start(command, **kwargs):
        assert "fake-key" not in repr(command)
        assert "GEMINI_API_KEY" not in kwargs["env"] and "GEMINI_API_KEY_FILE" not in kwargs["env"]
        assert command[0] == "ssh" and "StrictHostKeyChecking=yes" in command
        assert "127.0.0.1:18801:127.0.0.1:8999" in command
        assert command[-2] == "user@host" and "/mnt/usb/catman-io" in command[-1]
        if sample:
            assert "-L" not in command and command[-1].endswith("wav /live/wake-y4.wav")
        else:
            assert "127.0.0.1:8888:127.0.0.1:18765" in command and command[-1].endswith("webdemo")
        return nullcontext(proc)

    monkeypatch.setattr(live_usb.subprocess, "Popen", start)
    assert live_usb.main() == 0
    assert proc.stdin.getvalue() == (b"fake-key-from-env\n" if sample else b"fake-key-from-file\n")
    out, err = capsys.readouterr()
    assert "fake-key" not in out + err
    if not sample:
        assert "127.0.0.1:8888/dialog" in out and "internal" not in out


def test_usb_invalid_secret_does_not_start_ssh(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["live_usb.py", "user@host"])
    monkeypatch.setenv("GEMINI_API_KEY", "GEMINI_API_KEY=secret-value")
    monkeypatch.setattr(live_usb.subprocess, "Popen", lambda *_a, **_kw: pytest.fail("unexpected SSH"))
    with pytest.raises(SystemExit) as exc:
        live_usb.main()
    assert "secret-value" not in str(exc.value)
