"""本机成员管理。需要设备数据目录的读写权，不接受 API 令牌或模型工具调用。"""

from __future__ import annotations

import sys
import time
from collections import deque
from itertools import takewhile
from pathlib import Path

import numpy as np

from catman_io.audio.frames import FRAME_SECONDS, iter_frames, read_wav
from catman_io.config import Config

from .profiles import SAMPLES, Member, Profiles, valid_name
from .remote import SpeakerClient
from .skill import Approval, MemberSkill

# 终端只显示已知的本机原因，不回显网络响应、路径、请求头或底层错误。
_HINTS = {
    "no pending member request": "当前没有等待确认的操作。请核对配置和数据目录。",
    "member request expired": "请求已过期或已被其他终端处理。",
    "duplicate member name": "此称呼已登记，请使用其他称呼。",
    "duplicate speaker": "声音与已有成员太接近，请核对成员列表或重新录入。",
    "expected one member by name or ID": "没有唯一对应的成员，请用 member list 查看编号。",
    "invalid member name": "称呼请用 1 至 16 个字母或汉字，可含内部空格。",
    "enable voiceprint before enrollment": "请先启用 voiceprint.enabled 并配置 Voice 服务。",
    "wake word not detected": "没有检测到唤醒词，请在安静环境下再试。",
    "speaker sample unavailable or inconsistent": "提取失败或样本不一致，请检查声纹服务并重新录入。",
}


def _ask(description: str) -> bool:
    return input(f"{description}\n请核对操作，输入「确认」继续，其他输入取消 > ").strip() in ("确认", "確認")


def _target(profiles: Profiles, text: str) -> Member:
    matches = [m for m in profiles.members() if m.name == text or (len(text) >= 8 and m.key.startswith(text))]
    if len(matches) != 1:
        raise ValueError("expected one member by name or ID")
    return matches[0]


def _clips(cfg: Config, paths: list[Path] | None):
    from catman_io.wakeword import WakeWordDetector

    w = cfg.wakeword
    detector = WakeWordDetector(
        w.models or None,
        threshold=w.threshold,
        patience=w.patience,
        cooldown=w.cooldown,
        vad_threshold=w.vad_threshold,
    )
    ring = deque(maxlen=int(1.5 / FRAME_SECONDS))

    def capture(frames):
        ring.clear()
        detector.reset()
        for frame in frames:
            ring.append(frame)
            if detector.process(frame):
                return np.concatenate(ring)
        raise ValueError("wake word not detected")

    if paths:
        padding = np.zeros(16000, dtype=np.int16)
        for path in paths:
            audio = read_wav(path, channel=cfg.audio.channel)
            yield capture(iter_frames(np.concatenate([padding, audio, padding])))
    else:
        from catman_io.audio.capture import MicCapture

        a = cfg.audio
        for speed in ("平常语速", "稍快", "稍慢"):
            input(f"按回车开始录音，然后用{speed}叫一次「小貓人」 > ")
            with MicCapture(device=a.device, channel=a.channel, sample_rate=a.sample_rate) as mic:
                deadline = time.monotonic() + 15
                audio = capture(takewhile(lambda _, end=deadline: time.monotonic() < end, mic.frames()))
            yield audio


def run(args) -> int:
    try:
        cfg = Config.load(args.config)
        profiles = Profiles(cfg)
        if args.sub == "list":
            for member in profiles.members():
                print(member.key[:8], member.name)
            return 0
        if args.sub == "confirm":
            approved = Approval(profiles).confirm(_ask)
            print("已回应，请以设备播报的保存结果为准。" if approved else "已取消。")
            return 0
        target = None if args.sub == "register" else _target(profiles, args.member)
        skill = MemberSkill(args.sub, target)
        if args.sub in ("register", "rename"):
            if not valid_name(args.name):
                raise ValueError("invalid member name")
            skill.name = args.name
        if args.sub in ("register", "record"):
            if not cfg.voiceprint.enabled:
                raise ValueError("enable voiceprint before enrollment")
            client = SpeakerClient(cfg)
            try:
                client.start()
                for audio in _clips(cfg, args.wav):
                    vector = client.sample(audio).result(timeout=cfg.voiceprint.timeout * 2 + 1)
                    if vector is None or not profiles.consistent(skill.samples, vector):
                        raise ValueError("speaker sample unavailable or inconsistent")
                    skill.samples.append(vector)
                    print(f"已采集 {len(skill.samples)}/{SAMPLES}")
            finally:
                client.close()
        if _ask(skill.description()):
            print(skill.apply(profiles))
        else:
            print("已取消。")
        return 0
    except (EOFError, KeyboardInterrupt):
        print("已取消。")
        return 1
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, ImportError) as exc:
        hint = _HINTS.get(str(exc), f"Member operation failed ({type(exc).__name__}).")
        print(hint, file=sys.stderr)
        return 1
