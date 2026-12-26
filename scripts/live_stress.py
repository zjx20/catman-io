"""用测试录音测 Gemini 4 Live 单连接连续对话。只做模拟工具应答，不执行动作。

python -m scripts.live_stress --tools 64 --turns 16 报时.wav 计时.wav
只连接一次，正常收齐 turnComplete 才发下一句。输出 JSONL 供与 AI Studio 的时间轴对照。
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import tempfile
import time
from pathlib import Path

import numpy as np

from catman_io.audio.frames import FRAME_SAMPLES, SAMPLE_RATE, read_wav
from catman_io.config import Config, ConfigError, LiveConfig
from catman_io.responder import build_responder
from catman_io.stream.gemini import GeminiSocket, LiveBusy, LiveError
from catman_io.stream.session import history_seed
from catman_io.stream.tools import GUARD, setup


def extra_tools(count: int) -> list[dict]:
    """每个区域声明一组只读查询，沿用真实工具的语种、请求类型和多步骤参数。"""
    metrics = ("室溫", "濕度", "光度", "用電量", "空氣質素", "水位", "噪音", "氣壓")
    tools = []
    for index in range(count):
        zone, metric = divmod(index, len(metrics))
        tools.append(
            {
                "type": "function",
                "name": f"sensor_{zone + 1:02d}_{metric + 1}",
                "description": f"查詢第 {zone + 1} 區嘅{metrics[metric]}，只提供感應器讀數。測試用途。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        **GUARD,
                        "period": {"type": "string", "enum": ["now", "hour", "day"]},
                    },
                    "required": ["spoken_language", "request_kind"],
                },
            }
        )
    return tools


def declarations(count: int) -> tuple[str, list[dict]]:
    # 只载入内置规则，不能把用户的现场配置、真实设备、外部接口接到压测里。
    with tempfile.TemporaryDirectory() as directory:
        cfg = Config(data_dir=directory, live=LiveConfig(enabled=True))
        responder = build_responder(cfg)
        prompt, tools = setup(responder, responder.router.rules)
    if count < len(tools):
        raise ValueError(f"at least {len(tools)} tools are needed")
    return prompt, tools + extra_tools(count - len(tools))


def lessons(count: int, offset: int = 0) -> list[dict]:
    """生成虚构的粤语练习记录，始终不读取用户日志。"""
    places = ("街市", "公園", "書店", "戲院", "圖書館", "博物館", "茶餐廳", "碼頭")
    records = []
    for i in range(count):
        place = places[i % len(places)]
        records.append(
            {
                "user": (
                    f"第{offset + i + 1}次練習，我想去{place}。我同朋友約咗下晝{i % 6 + 1}點喺門口等。"
                    "我想問路，又想知道要行幾耐。可唔可以教我用廣東話點講會自然啲？"
                    "唔該你講慢少少，等我可以跟住練習。"
                ),
                "assistant": (
                    f"你可以咁問：「唔好意思，請問去{place}應該點行呀？由呢度行過去要幾耐呀？」"
                    f"如果想搭巴士，亦可以問：「唔該，去{place}喺邊個站落車會近啲呀？」"
                    "問路之前講聲「唔好意思」，人哋答咗之後就講聲「唔該晒」。"
                    "試吓先講地方名，再將成句連埋一齊講。"
                ),
            }
        )
    return records


def simulated_result(name: str, turn: int, rows: int, *, more: bool) -> dict:
    # 模拟查询附带的时间序列，每轮最多附加一次。压测绝不访问 ActionRegistry。
    answer = {"time_now": "而家朝早九點半。", "date_today": "今日係十二月二十五號。"}
    result = {"ok": True, "spoken": not more, "simulated": True, "reply": answer.get(name, "好。")}
    if rows:
        result["samples"] = [
            [turn * 10000 + i, (i * 17 + turn) % 240, (i * 29 + turn) % 100] for i in range(rows)
        ]
    return result


def emit(kind: str, **fields) -> None:
    at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")
    print(json.dumps({"event": kind, "utc": at, **fields}, ensure_ascii=False), flush=True)


async def exchange(
    socket: GeminiSocket,
    pcm: np.ndarray,
    turn: int,
    speed: float,
    rows: int,
    max_calls: int,
    realtime_examples: int = 0,
) -> dict:
    await socket.send("input.audio.activity_start")
    if realtime_examples:
        # 实验对照：作为本轮全新的文字输入发送。日常语音管线不会这样发送历史。
        records = lessons(realtime_examples, (turn - 1) * realtime_examples)
        notes = "本輪附上廣東話練習教材片段，僅供參考，請按最新語音回答。\n" + json.dumps(
            records, ensure_ascii=False, separators=(",", ":")
        )
        await socket.send("input.text", text=notes)
        emit("extra_text", turn=turn, chars=len(notes))
    start = time.monotonic()
    sent = 0
    for offset in range(0, len(pcm), FRAME_SAMPLES):
        frame = pcm[offset : offset + FRAME_SAMPLES]
        await socket.audio(frame.astype("<i2", copy=False).tobytes())
        sent += len(frame)
        await asyncio.sleep(max(0, start + sent / SAMPLE_RATE / speed - time.monotonic()))
    await socket.send("input.audio.activity_end")
    end = time.monotonic()
    first = None
    calls = 0
    attached = 0
    sample_bytes = 0
    counts = {}
    while True:
        event = await socket.receive()
        kind = event["event_type"]
        if kind == "usage":
            counts = event["counts"]
        elif kind in ("interaction.requires_reconnection", "output.interrupted"):
            raise LiveError(kind)
        elif kind == "interaction.status_update" and event.get("status") == "idle":
            return {
                "turn": turn,
                "audio_s": round(sent / SAMPLE_RATE, 3),
                "first_ms": round(1000 * (first - end)) if first else None,
                "calls": calls,
                "rows": attached,
                "sample_bytes": sample_bytes,
                "usage": counts,
            }
        elif kind == "output.transcript.start" and event.get("source") == "model":
            first = first or time.monotonic()
        elif kind == "function_call":
            first = first or time.monotonic()
            calls += 1
            if calls > max_calls:
                raise LiveError("tool call limit reached")
            name = event["name"]
            n = rows if name != "speak" and not attached else 0
            attached += n
            more = event.get("arguments", {}).get("more") is True
            result = simulated_result(name, turn, n, more=more)
            if n:
                # 只计附加数组的紧凑 JSON（ASCII 数字和分隔符），不含协议封装。
                sample_bytes = len(json.dumps(result["samples"], separators=(",", ":")))
            await socket.send(
                "function_result",
                call_id=event["call_id"],
                name=name,
                result=result,
            )


async def run(socket: GeminiSocket, args: argparse.Namespace, clips: list[np.ndarray]) -> int:
    prompt, tools = declarations(args.tools)
    history = history_seed(lessons(args.history_turns), 65536)
    started = time.monotonic()
    completed = 0
    timings = []
    signal = "complete"
    stage = "connect"
    emit(
        "start",
        model=socket.config.model,
        tools=len(tools),
        turns=args.turns,
        speed=args.speed,
        result_rows=args.result_rows,
        history_turns=args.history_turns,
        history_chars=len(history),
        realtime_examples=args.realtime_examples,
    )
    try:
        await asyncio.wait_for(socket.connect(prompt, tools, history=history), socket.config.connect_timeout)
        emit("connected", elapsed_s=round(time.monotonic() - started, 3))
        stage = "turn"
        for i in range(args.turns):
            row = await asyncio.wait_for(
                exchange(
                    socket,
                    clips[i % len(clips)],
                    i + 1,
                    args.speed,
                    args.result_rows,
                    socket.config.max_tool_calls,
                    args.realtime_examples,
                ),
                timeout=socket.config.response_timeout + 12,
            )
            completed += 1
            elapsed = time.monotonic() - started
            timings.append(elapsed)
            emit("turn", elapsed_s=round(elapsed, 3), **row)
    except asyncio.CancelledError:
        signal = "cancelled"
        raise
    except LiveBusy as exc:
        signal = exc.signal
        emit("busy", stage=stage, turn=completed + 1, signal=signal, retry_seconds=exc.retry_after)
        return 2
    except Exception as exc:
        # 禁止打印含请求信息的异常，协议错误只带已脱敏的内部信息。
        signal = "error"
        emit(
            "error",
            stage=stage,
            turn=completed + 1,
            reason=str(exc) if isinstance(exc, LiveError) else type(exc).__name__,
        )
        return 1
    finally:
        await socket.close(abort=signal != "complete")
        # 滚动一分钟只统计完成轮数。各轮 promptTokenCount 包含旧上下文，不能累加当作 TPM。
        peak = max((sum(t - 60 < u <= t for u in timings) for t in timings), default=0)
        emit(
            "finish",
            completed=completed,
            peak_turns_60s=peak,
            elapsed_s=round(time.monotonic() - started, 3),
            signal=signal,
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", nargs="+", type=Path, help="循环播放的单句测试录音，原声会上传给 Google")
    parser.add_argument("--tools", type=int, default=13, help="工具总数，含内置工具和 speak")
    parser.add_argument("--turns", type=int, default=8, help="连续回合数，最多 60")
    parser.add_argument("--speed", type=float, choices=(1, 2, 4), default=1, help="推流速度倍数")
    parser.add_argument("--result-rows", type=int, default=0, help="模拟工具返回的采样行数，每轮至多一次")
    parser.add_argument("--history-turns", type=int, default=0, help="首次发声前注入的模拟历史轮数，最多 256")
    parser.add_argument(
        "--realtime-examples",
        type=int,
        default=0,
        help="额外按实时文本发送的每轮练习条数，可能触发项目限流，默认关闭",
    )
    args = parser.parse_args(argv)
    if not 1 <= args.turns <= 60 or not 13 <= args.tools <= 512 or not 0 <= args.result_rows <= 1024:
        parser.error("expected 1-60 turns, 13-512 tools and 0-1024 result rows")
    if not 0 <= args.history_turns <= 256:
        parser.error("expected 0-256 simulated history turns")
    if not 0 <= args.realtime_examples <= 112 or args.realtime_examples * args.turns > 448:
        parser.error("expected 0-112 realtime examples per turn and at most 448 in total")
    clips = [read_wav(path) for path in args.wav[: args.turns]]
    if any(not 0 < len(clip) <= 12 * SAMPLE_RATE for clip in clips):
        parser.error("expected nonempty audio clips of at most 12 seconds")
    try:
        return asyncio.run(run(GeminiSocket(LiveConfig(enabled=True)), args, clips))
    except ConfigError as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
