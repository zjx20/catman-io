"""本机浏览器试听 Voice 的 ko-f 音色，也可导出不依赖服务器的单文件 HTML。

python -m scripts.voice_preview --env-file cnb-asr-service-endpoint-and-token.env
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import html
import io
import json
import os
import time
import wave
from collections.abc import AsyncIterator
from contextlib import aclosing
from pathlib import Path

import numpy as np
from aiohttp import web

from catman_io.asr.remote import RemoteRecognizer
from catman_io.audio.frames import SAMPLE_RATE
from catman_io.config import ConfigError, RemoteAsrConfig, RemoteTtsConfig, TtsConfig, VoiceConfig
from catman_io.tts.protocol import MAX_TEXT
from catman_io.tts.remote import RemoteTTS
from catman_io.voice import RemoteError, RemoteUnavailable, VoiceDiscovery

ENDPOINT, TOKEN = "CNB_VOICE_ENDPOINT", "CNB_VOICE_TOKEN"
TEMPLATE = Path(__file__).with_suffix(".html")
SAMPLES = (
    ("日常", "打招呼", "早晨呀，我係小貓人。今日想同我傾啲咩呀？"),
    ("日常", "设置闹钟", "好呀，已經幫你較咗聽朝七點半嘅鬧鐘喇。"),
    ("日常", "出门提醒", "聽日朝早可能會落雨，記住帶遮呀！"),
    ("日常", "等一等", "我幫你查緊，等多一陣吖。"),
    ("学粤语", "跟读练习", "廣東話可以講「而家幾點呀？」你試吓講一次吖。"),
    ("学粤语", "六个声调", "詩、史、試、時、市、事。"),
    ("学粤语", "买和卖", "「買」同「賣」嘅聲調唔同，買嘢嘅「買」，賣嘢嘅「賣」。"),
    ("学粤语", "多音字", "我行去銀行攞錢，返嚟順便買兩個菠蘿包。"),
    ("混读", "数字原文", "而家 7:30，仲有 15 分鐘就要出門口喇。"),
    ("混读", "数字口语化", "而家七點半，仲有十五分鐘就要出門口喇。"),
    ("混读", "中英混读", "你部 iPhone 未連到 Wi-Fi，試吓重新開機吖。"),
    ("混读", "粤语改写", "你部手機仲未連到無線網絡，試吓重新開機吖。"),
    ("长句", "茶餐厅点餐", "唔該，我想要個菠蘿油，同埋一杯凍奶茶，少甜少冰呀。"),
    (
        "长句",
        "慢慢练习",
        "得閒嘅話，不如我哋一齊練廣東話。你先聽我講一次，跟住慢慢讀，唔使急，讀錯咗都唔緊要。",
    ),
    (
        "长句",
        "带伞出门",
        "出面落緊大雨，地下好跣，記住行慢啲。等陣返到屋企，擺把遮喺門口，等佢乾咗先收埋啦。",
    ),
    (
        "长句",
        "睡前故事",
        "從前有一隻細細隻嘅貓仔，每晚都鍾意坐喺窗邊數星星。有一晚，佢數吓數吓，竟然發現有粒星星同佢眨眼喎。",
    ),
)


def voice_config(path: Path | None) -> VoiceConfig:
    """只读两个指定变量，不执行 shell。显式文件不能借用环境中另一套凭据。"""
    endpoint = os.getenv(ENDPOINT, "")
    if path:
        try:
            lines = path.read_text(encoding="utf-8-sig").splitlines()
        except (OSError, UnicodeError):
            raise ConfigError("cannot read voice env file") from None
        values = {}
        for line in lines:
            name, sep, value = line.partition("=")
            name = name.strip()
            if not sep or name not in (ENDPOINT, TOKEN):
                continue
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            if name in values or not value or "\x00" in value:
                raise ConfigError(f"invalid or duplicate {name}")
            values[name] = value
        if not values.keys() == {ENDPOINT, TOKEN}:
            raise ConfigError(f"expected {ENDPOINT} and {TOKEN} in voice env file")
        endpoint = values[ENDPOINT]
        os.environ[TOKEN] = values[TOKEN]
    if not endpoint:
        raise ConfigError(f"set {ENDPOINT}")
    return VoiceConfig(discovery_url=endpoint, token_env=TOKEN)


class Preview:
    """复用设备端的预连、分块和取消逻辑。没有动作、麦克风、第三方兜底或会话日志。"""

    def __init__(self, cfg: VoiceConfig):
        directory = VoiceDiscovery(cfg)
        # 每包都交给浏览器，保留到包时刻。试听时只在播放端缓冲一次。
        remote = RemoteTtsConfig(voice="ko-f", first_audio_timeout=8, startup_buffer_ms=0)
        self.tts = RemoteTTS(TtsConfig(backend="remote", timeout=45, remote=remote), directory=directory)
        self.asr = RemoteRecognizer(RemoteAsrConfig(), directory=directory)

    def start(self) -> None:
        self.tts.start()
        self.asr.start()

    def close(self) -> None:
        self.tts.close()
        self.asr.close()

    async def events(self, text: str, check: bool) -> AsyncIterator[dict]:
        loop = asyncio.get_running_loop()
        # 客户端已限制单句最多 60 秒 PCM。回调来自 TTS I/O 线程，不在回调里等待浏览器。
        packets: asyncio.Queue[tuple[float, bytes] | None] = asyncio.Queue()
        start = time.monotonic()
        first = None

        def play(part: np.ndarray) -> None:
            nonlocal first
            now = time.monotonic()
            if first is None:
                first = now
            packet = (round((now - start) * 1000, 2), part.astype("<i2", copy=False).tobytes())
            loop.call_soon_threadsafe(packets.put_nowait, packet)

        async def run():
            try:
                return await self.tts.synthesize_async(text, on_audio=play), time.monotonic()
            finally:
                packets.put_nowait(None)

        task = asyncio.create_task(run())
        try:
            while (packet := await packets.get()) is not None:
                at_ms, pcm = packet
                yield {"pcm": base64.b64encode(pcm).decode("ascii"), "at_ms": at_ms}
            audio, end = await task
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if first is None or not len(audio):
            raise RemoteError("empty audio")
        yield {
            "samples": len(audio),
            "play_ms": round((first - start) * 1000),
            "total_ms": round((end - start) * 1000),
        }
        if check:
            stream = self.asr.seal(audio)
            try:
                result = await asyncio.to_thread(stream.result)
            except asyncio.CancelledError:
                stream.cancel()
                raise
            except RemoteError:
                yield {"asr_error": True}
            else:
                yield {"asr": result.text, "lid": result.language}


def render(records: list[dict] | None = None) -> str:
    """线上只发例句。导出时把 WAV 放进原生控件，无脚本时也可逐句播放。"""
    native = []
    items = []
    for index, (group, title, text) in enumerate(SAMPLES):
        item = {"cat": group, "title": title, "text": text}
        if records is not None:
            record = records[index]
            # 不把配置、原始响应或端点带进导出的文件。
            for key in ("play_ms", "total_ms", "asr", "lid", "asr_error", "packets"):
                if key in record:
                    item[key] = record[key]
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wav:
                wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", ""))
                wav.writeframes(record["audio"])
            encoded = base64.b64encode(buf.getvalue()).decode("ascii")
            native.append(
                f"<p>{index + 1}. {html.escape(text)}</p>"
                f'<audio preload="none" controls src="data:audio/wav;base64,{encoded}"></audio>'
            )
        items.append(item)
    payload = json.dumps(items, ensure_ascii=False).replace("<", "\\u003c")
    template = TEMPLATE.read_text(encoding="utf-8")
    return template.replace("<!--NATIVE-->", "".join(native)).replace("/*SAMPLES*/", payload)


async def export(preview: Preview, path: Path) -> None:
    records = []
    preview.start()
    try:
        for _, _, text in SAMPLES:
            audio = bytearray()
            packets = []
            record = {"audio": audio, "packets": packets}
            async for event in preview.events(text, True):
                if "pcm" in event:
                    chunk = base64.b64decode(event["pcm"])
                    audio.extend(chunk)
                    packets.append([event["at_ms"], len(chunk) // 2])
                else:
                    record.update(event)
            records.append(record)
            print(f"Generated {len(records)}/{len(SAMPLES)}", flush=True)
    finally:
        preview.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(records), encoding="utf-8")


def make_app(preview: Preview) -> web.Application:
    """浏览器仅访问回环 HTTP。同源 JSON POST 收到逐行音频，连接断开即取消上游。"""
    app = web.Application(client_max_size=8192, handler_args={"auto_decompress": False})
    busy = asyncio.Lock()

    @web.middleware
    async def local(request, handler):
        if request.url.host not in ("127.0.0.1", "localhost"):
            raise web.HTTPForbidden()
        if request.headers.get("Origin", f"http://{request.host}") != f"http://{request.host}":
            raise web.HTTPForbidden()
        return await handler(request)

    async def index(request):
        return web.Response(
            text=render(),
            content_type="text/html",
            headers={
                "Cache-Control": "no-store",
                "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; "
                "style-src 'unsafe-inline'; media-src blob: data:; img-src data:; "
                "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'",
            },
        )

    async def synthesize(request):
        if request.content_type != "application/json":
            raise web.HTTPUnsupportedMediaType()
        try:
            body = json.loads(await request.read())
        except (ValueError, RecursionError):
            raise web.HTTPBadRequest() from None
        if not isinstance(body, dict) or body.keys() - {"text", "check"}:
            raise web.HTTPBadRequest()
        text, check = body.get("text"), body.get("check", False)
        if (
            not isinstance(text, str)
            or type(check) is not bool
            or len(text) > MAX_TEXT
            or not any(c.isalnum() for c in text)
            or not all(c.isprintable() or c.isspace() for c in text)
        ):
            raise web.HTTPBadRequest()
        if busy.locked():
            raise web.HTTPConflict()
        async with busy:
            response = web.StreamResponse(
                headers={"Content-Type": "application/x-ndjson", "Cache-Control": "no-store"}
            )
            await response.prepare(request)
            try:
                async with aclosing(preview.events(text.strip(), check)) as events:
                    async for event in events:
                        await response.write((json.dumps(event) + "\n").encode())
            except RemoteUnavailable:
                await response.write(b'{"error":"unavailable"}\n')
            except RemoteError as exc:
                if str(exc) in ("HTTP 401", "HTTP 403"):
                    await response.write(b'{"error":"auth"}\n')
                else:
                    await response.write(b'{"error":"rejected"}\n')
            return response

    async def lifetime(app):
        preview.start()
        try:
            yield
        finally:
            await asyncio.to_thread(preview.close)

    app.cleanup_ctx.append(lifetime)
    app.middlewares.append(local)
    app.router.add_get("/", index)
    app.router.add_post("/synthesize", synthesize)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Audition the Catman Voice Cantonese preset")
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--export", type=Path, help="generate a standalone HTML file and exit")
    args = parser.parse_args()
    try:
        preview = Preview(voice_config(args.env_file))
        if args.export:
            asyncio.run(export(preview, args.export))
        else:
            web.run_app(
                make_app(preview),
                host="127.0.0.1",
                port=args.port,
                access_log=None,
                handler_cancellation=True,
            )
    except (ConfigError, RemoteError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
