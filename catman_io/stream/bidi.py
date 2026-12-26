"""Gemini 4 Live 的 BidiGenerateContent 消息，转换成会话层使用的转写、工具和回合事件。

参考 https://aistudio.google.com/docs/live-api/get-started-websocket 。协议只传 JSON。
忽略原生音频、内部推理和会话恢复令牌。用量只取数字，不能据此判断是否限流。
"""

from __future__ import annotations

import time
from collections import deque


def setup_message(model: str, instruction: str, tools: list[dict], *, history: bool) -> dict:
    # 默认快速模式支持同步工具调用。查询需要等真实结果再决定下一步；speak 只向本机交付文字。
    declarations = [
        {
            "name": fn["name"],
            "description": fn["description"],
            "parametersJsonSchema": fn["parameters"],
            "behavior": "NON_BLOCKING" if fn["name"] == "speak" else "BLOCKING",
        }
        for fn in tools
    ]
    settings = {
        "model": f"models/{model}",
        "generationConfig": {"responseModalities": ["AUDIO"]},
        "systemInstruction": {"parts": [{"text": instruction}]},
        # 长对话由服务端按需移出最早的上下文，继续在同一个连接里收发语音。
        "contextWindowCompression": {"slidingWindow": {}},
        "realtimeInputConfig": {"automaticActivityDetection": {"disabled": True}},
        "inputAudioTranscription": {},
        "outputAudioTranscription": {},
    }
    if declarations:
        settings["tools"] = [{"functionDeclarations": declarations}]
    if history:
        settings["historyConfig"] = {"initialHistoryInClientContent": True}
    return {"setup": settings}


def history_message(history: str) -> dict:
    # 配合 initialHistoryInClientContent，标明历史已发完。此处不会触发回复，接下来才发实时语音。
    return {
        "clientContent": {"turns": [{"role": "user", "parts": [{"text": history}]}], "turnComplete": True}
    }


class Bidi:
    """每个 WebSocket 一份状态。同一条服务端消息可能既有转写，也有多个工具请求。"""

    def __init__(self) -> None:
        self.events: deque[dict] = deque()
        self._sources: set[str] = set()
        self._pending: dict[str, str] = {}
        self._results: list[dict] = []
        self._activity_open = False
        self._awaiting_text = False
        self._early: list[dict] = []
        self.deadline: float | None = None

    def release_early_calls(self) -> None:
        """工具可以先于转写到达。等不到完整输入就标记为不可执行，由本机回复。"""
        if self._activity_open or self._awaiting_text:
            for call in self._early:
                call["input_incomplete"] = True
        self.events.extend(self._early)
        self._early.clear()
        self.deadline = None

    def encode(self, event: str, fields: dict) -> dict | None:
        if event == "input.audio.activity_start":
            return {"realtimeInput": {"activityStart": {}}}
        if event == "input.audio.activity_end":
            return {"realtimeInput": {"activityEnd": {}}}
        if event == "input.audio.append":
            return {"realtimeInput": {"audio": {"mimeType": "audio/pcm;rate=16000", "data": fields["data"]}}}
        if event == "input.text":
            return {"realtimeInput": {"text": fields["text"]}}
        if event != "function_result":
            raise ValueError("unsupported Live client message")
        cid, name = fields["call_id"], fields["name"]
        if self._pending.pop(cid, None) != name:
            return None
        result = fields["result"]
        self._results.append(self._result(cid, name, result))
        if result.get("spoken"):
            # 本机已答复或拒绝。把同批还未运行的调用明确标为跳过，不能留给下一轮。
            for other_id, other_name in self._pending.items():
                self._results.append(self._result(other_id, other_name, {"ok": False, "skipped": True}))
            self._pending.clear()
            self.events = deque(e for e in self.events if e["event_type"] != "function_call")
        if self._pending:
            return None
        results, self._results = self._results, []
        return {"toolResponse": {"functionResponses": results}}

    @staticmethod
    def _result(cid: str, name: str, result: dict) -> dict:
        reply = {"id": cid, "name": name, "response": result}
        if name == "speak":
            reply["scheduling"] = "SILENT"
        return reply

    def _end_transcript(self, source: str) -> None:
        if source in self._sources:
            self._sources.remove(source)
            self.events.append({"event_type": "output.transcript.stop", "transcript_id": source})

    def _transcript(self, source: str, part: dict) -> None:
        # Bidi 逐段追加，可能有空包。每一方在首段文字处开始，turnComplete 时收口。
        if text := part.get("text"):
            if source not in self._sources:
                self._sources.add(source)
                self.events.append(
                    {"event_type": "output.transcript.start", "transcript_id": source, "source": source}
                )
            self.events.append(
                {"event_type": "output.transcript.delta", "transcript_id": source, "text": text}
            )
        if part.get("finished"):
            self._end_transcript(source)

    def decode(self, message: dict) -> None:
        if "setupComplete" in message:
            self.events.append({"event_type": "interaction.created"})
        if "goAway" in message:
            self.events.append({"event_type": "interaction.requires_reconnection"})
        if usage := message.get("usageMetadata"):
            # 可能和 turnComplete 在同一包。及时交给观测端，不能归到下一轮。
            counts = {}
            for key in (
                "promptTokenCount",
                "cachedContentTokenCount",
                "responseTokenCount",
                "totalTokenCount",
            ):
                if type(usage.get(key)) is int:
                    counts[key] = usage[key]
            for detail in usage.get("promptTokensDetails") or []:
                kind, n = detail.get("modality"), detail.get("tokenCount")
                if kind in ("TEXT", "AUDIO") and type(n) is int:
                    counts[kind] = counts.get(kind, 0) + n
            self.events.append({"event_type": "usage", "counts": counts})
        activity = (message.get("voiceActivity") or {}).get("type")
        if activity == "ACTIVITY_START":
            # 提前由本机答复后，远端可能又发工具请求。新一轮不能等这些过期的结果凑齐。
            self._pending.clear()
            self._results.clear()
            self._sources.clear()
            self._activity_open = self._awaiting_text = True
            self._early.clear()
            self.deadline = None
        content = message.get("serverContent") or {}
        if content.get("interrupted") or message.get("toolCallCancellation"):
            self._pending.clear()
            self._results.clear()
            self._sources.clear()
            self._early.clear()
            self.deadline = None
            self.events.append({"event_type": "output.interrupted"})
            return
        user = content.get("inputTranscription") or {}
        self._transcript("user", user)
        # 「幫我計五分鐘」可能只係「幫我計五分鐘呢句講得啱唔啱」的前半段。
        # 已收到起点时，动作必须等到用户转写和终点都到达。只要次序正常就不会增加等待。
        if (user.get("text") or "").strip():
            self._awaiting_text = False
        if activity == "ACTIVITY_END" or user.get("finished"):
            self._activity_open = False
        if self._early and not self._awaiting_text and not self._activity_open:
            self.release_early_calls()
        self._transcript("model", content.get("outputTranscription") or {})
        calls = (message.get("toolCall") or {}).get("functionCalls", [])
        for i, call in enumerate(calls):
            cid, name = call.get("id"), call.get("name")
            if cid in self._pending:
                continue
            self._pending[cid] = name
            args = call.get("args", {})
            if i + 1 < len(calls) and isinstance(args, dict):
                args = {**args, "more": True}
            event = {"event_type": "function_call", "call_id": cid, "name": name, "arguments": args}
            if self._activity_open or self._awaiting_text:
                self.deadline = self.deadline or time.monotonic() + 0.35
                self._early.append(event)
            else:
                self.events.append(event)
        if content.get("turnComplete"):
            self.release_early_calls()
            self._end_transcript("user")
            self._end_transcript("model")
            self.events.append({"event_type": "interaction.status_update", "status": "idle"})
