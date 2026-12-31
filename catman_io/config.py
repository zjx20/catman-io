"""运行时配置（YAML）。示例见仓库根目录 config.example.yaml。

所有 section 都有默认值：不写就是"用默认 / 关掉该功能"。密钥一律不进 YAML，
而是用 ``*_env`` 字段指向环境变量，用到时才读（见 :func:`secret`）。
"""

from __future__ import annotations

import dataclasses
import os
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.request import getproxies, proxy_bypass

import yaml


class ConfigError(ValueError):
    pass


@dataclass
class AudioConfig:
    device: int | str | None = None  # sounddevice 设备编号或名字子串；None = 系统默认
    channel: int = 0  # 多声道设备取哪一路
    sample_rate: int | None = None  # None = 优先 16 kHz，不支持则自动重采样
    output_device: int | str | None = None  # 扬声器；None = 系统默认


@dataclass
class WakeWordConfig:
    models: list[str] = field(default_factory=list)  # 空 = 用随包附带的模型
    threshold: float = 0.5
    patience: int = 1
    cooldown: float = 2.0
    vad_threshold: float = 0.0  # openWakeWord 打分后再用 VAD 过滤
    gate_threshold: float = 0.1  # 待机时先过人声检测，0 表示持续运行唤醒模型

    def __post_init__(self) -> None:
        if not 0 <= self.gate_threshold <= 1:
            raise ConfigError("wakeword.gate_threshold must be between 0 and 1")


@dataclass
class VadConfig:
    """端点检测（唤醒之后判断一句话何时开始、何时说完）。"""

    start_threshold: float = 0.6  # 人声概率高于它算"开始说"
    end_threshold: float = 0.35  # 低于它算"停了"（滞回，避免抖动）
    start_frames: int = 2  # 连续多少帧高于 start_threshold 才算开始
    pre_roll_ms: int = 300  # 开始说之前多保留一点，免得吃掉第一个字
    trailing_silence_ms: int = 600  # 停多久算说完
    min_speech_ms: int = 200  # 短于这个的当噪声丢掉
    max_utterance_ms: int = 60000  # 单次发言达到上限时强制切句
    no_speech_timeout_ms: int = 5000  # 唤醒后多久没人说话就放弃
    tail_pad_ms: int = 200  # 切句时在最后一帧人声后多留一点
    followup_start_threshold: float = 0.8  # 免唤醒跟进时的更严格阈值
    followup_start_frames: int = 3
    followup_guard_ms: int = 400  # 播完之后先不听一会，免得把自己的尾音当人声
    threads: int = 1


@dataclass
class VoiceConfig:
    """可选的统一发现入口。只供选了 remote 的后端使用。"""

    discovery_url: str = ""
    token_env: str = "CATMAN_IO_VOICE_TOKEN"

    def __post_init__(self) -> None:
        if not self.token_env:
            raise ConfigError("voice.token_env must not be empty")


@dataclass
class VoiceprintConfig:
    """只在真实唤醒时发送唤醒词，沿用 voice.token_env。"""

    enabled: bool = False
    url: str = ""  # 未配置统一发现时可显式指定直连地址
    timeout: float = 2.0  # 网络请求上限，主流程永远不等待
    threshold: float = 0.55
    margin: float = 0.08

    def __post_init__(self) -> None:
        if not 0 < self.timeout <= 30:
            raise ConfigError("voiceprint.timeout must be in (0, 30]")
        if not 0 < self.threshold <= 1 or not 0 < self.margin <= 1:
            raise ConfigError("voiceprint.threshold and margin must be in (0, 1]")


@dataclass
class RemoteAsrConfig:
    """设备复用一条识别连接，可通过固定入口发现当前实例。"""

    url: str = "http://127.0.0.1:8767/v1/asr"
    token_env: str = "CATMAN_IO_ASR_TOKEN"
    early_ms: int = 200
    timeout: float = 8.0
    require_cantonese: bool = True
    fallback_to_live: bool = False  # 明确授权故障时将当前句原声交给 Gemini Live
    discovery_url: str = ""  # 配置后优先发现直连地址，忽略静态 url
    fallback_url: str | None = None  # 显式指定固定入口，空串禁用。未指定时按故障切换策略决定
    live_on_miss: bool = False  # 混合模式：非粤语或规则未命中的有效语音也交给 Live

    def __post_init__(self) -> None:
        if not self.token_env:
            raise ConfigError("asr.remote.token_env must not be empty")
        if not 0 <= self.early_ms <= 60000:
            raise ConfigError("asr.remote.early_ms must be between 0 and 60000")
        if not 0 < self.timeout <= 60:
            raise ConfigError("asr.remote.timeout must be positive and at most 60 seconds")


@dataclass
class AsrConfig:
    backend: str = "sensevoice"  # sensevoice | wenet_yue | remote | none
    model: str = ""  # asr/models.py 里的模型名；空 = 该 backend 的默认模型
    model_dir: str = ""  # 空 = <data_dir>/models/asr
    language: str = "yue"
    threads: int = 2
    use_itn: bool = True  # 逆文本正则化（数字、标点），SenseVoice 支持
    remote: RemoteAsrConfig = field(default_factory=RemoteAsrConfig)


@dataclass
class LiveMemoryConfig:
    """跨会话的聊天历史和记忆，独立于回合日志和录音。"""

    enabled: bool = False
    keep_days: int = 30
    max_bytes: int = 1048576
    recent_turns: int = 3
    recent_hours: int = 24
    recent_chars: int = 1500
    short_hours: int = 24
    short_chars: int = 1000
    long_chars: int = 3000

    def __post_init__(self) -> None:
        if not 1 <= self.keep_days <= 3650:
            raise ConfigError("live.memory.keep_days must be between 1 and 3650")
        if not 16384 <= self.max_bytes <= 16777216:
            raise ConfigError("live.memory.max_bytes must be between 16384 and 16777216")
        if not 0 <= self.recent_turns <= 16:
            raise ConfigError("live.memory.recent_turns must be between 0 and 16")
        for name in ("recent_hours", "short_hours"):
            if not 1 <= getattr(self, name) <= 24 * 365:
                raise ConfigError(f"live.memory.{name} must be between 1 and 8760")
        for name in ("recent_chars", "short_chars", "long_chars"):
            if not 1 <= getattr(self, name) <= 16384:
                raise ConfigError(f"live.memory.{name} must be between 1 and 16384")


@dataclass
class LiveConfig:
    """直接使用 Gemini，或在显式开启的混合对话和故障切换中使用。"""

    enabled: bool = False
    model: str = "gemini-4-live"
    api_key_env: str = "GEMINI_API_KEY"
    mode: str = "immersion"  # immersion 要求粤语指令，assistant 允许其他语言，tutor 只练习
    barge_in: bool = True  # 扬声器播放时也检测人声，需要设备支持回声消除
    prewarm_clock: bool = False  # 本分钟第一次听到指令时提前合成报时，内存只保留一句
    connect_timeout: float = 8.0
    response_timeout: float = 35.0
    progress_after: float = 2.0
    max_tool_calls: int = 5
    max_turns: int = 0  # 0 不按轮数主动换连接
    history_turns: int = 32  # 换连接时最多带多少轮文字，0 不把历史交给新连接
    history_chars: int = 12000  # 包含说明和动作状态的字符预算，优先保留最新的完整记录
    idle_seconds: float = 300.0  # 退回待机后最多保留这段时间的连接，期间不发送音频
    web_max_clients: int = 0  # 非零时限制 webdemo 同时加载的音频管线数
    memory: LiveMemoryConfig = field(default_factory=LiveMemoryConfig)

    def __post_init__(self) -> None:
        if self.mode not in ("immersion", "assistant", "tutor"):
            raise ConfigError("live.mode must be immersion, assistant or tutor")
        if not self.api_key_env or not self.model.strip():
            raise ConfigError("live.api_key_env and live.model must not be empty")
        if self.model == "gemini-live-duplex-1":
            raise ConfigError("Gemini Live Duplex does not support manual VAD, use gemini-4-live")
        if not (0 < self.connect_timeout <= 120 and 0 < self.response_timeout <= 300):
            raise ConfigError("invalid live.connect_timeout or live.response_timeout")
        if not (0 <= self.progress_after <= 300 and self.max_tool_calls > 0 and self.max_turns >= 0):
            raise ConfigError("invalid live.progress_after, live.max_tool_calls or live.max_turns")
        if not 0 <= self.history_turns <= 256:
            raise ConfigError("live.history_turns must be between 0 and 256")
        if not 1024 <= self.history_chars <= 65536:
            raise ConfigError("live.history_chars must be between 1024 and 65536")
        if not 0 <= self.idle_seconds <= 3600:
            raise ConfigError("live.idle_seconds must be between 0 and 3600")
        if self.web_max_clients < 0:
            raise ConfigError("live.web_max_clients must be non-negative")


@dataclass
class LLMConfig:
    """OpenAI 兼容的 chat completions 端点（Gemini 兼容端点、OpenAI、DeepSeek、本地 vLLM 都行）。"""

    enabled: bool = False
    base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    model: str = ""
    api_key_env: str = "CATMAN_IO_LLM_API_KEY"
    timeout: float = 4.0
    temperature: float = 0.0
    max_tokens: int = 256


@dataclass
class IntentLLMConfig(LLMConfig):
    tool_choice: str = "auto"  # auto | required（有的端点不支持 required）
    answer_chat: bool = False  # 模型直接回了文本就当回复念出来，不再进大脑
    shadow_rate: float = 0.0  # 规则命中后抽样再问一次 LLM 做对照（后台，不影响延迟）


@dataclass
class IntentContextConfig:
    rooms: list[str] = field(default_factory=list)  # 房间名，给 room 槽位和 LLM 提示
    home: str = ""  # 一句话描述这个家 / 设备，放进 LLM 提示
    extra: str = ""  # 额外提示词


@dataclass
class IntentConfig:
    rules_dir: str = ""  # 现场规则目录（catman 改的那份）；空 = <data_dir>/intent/rules
    cases_file: str = ""  # 回归用例；空 = <data_dir>/intent/cases.jsonl
    llm: IntentLLMConfig = field(default_factory=IntentLLMConfig)
    context: IntentContextConfig = field(default_factory=IntentContextConfig)


@dataclass
class BrainLLMConfig(LLMConfig):
    timeout: float = 30.0
    max_tokens: int = 400
    system_prompt: str = ""  # 空 = 内置的"简短粤语口语"提示
    memory_minutes: float = 10.0  # 短期记忆：最近几分钟的对话带进上下文
    memory_turns: int = 6


@dataclass
class CatmanConfig:
    base_url: str = ""  # 例如 http://192.168.1.1:8787；空 = 不接 catman
    token_env: str = "CATMAN_ADMIN_TOKEN"
    timeout: float = 5.0


@dataclass
class BrainConfig:
    llm: BrainLLMConfig = field(default_factory=BrainLLMConfig)
    catman: CatmanConfig = field(default_factory=CatmanConfig)


@dataclass
class RemoteTtsConfig:
    """合成协议只指定语言和可选的音色。具体引擎由服务端选择。"""

    url: str = "http://127.0.0.1:8768/v1/tts"
    token_env: str = "CATMAN_IO_TTS_TOKEN"
    lang: str = "yue"
    voice: str = ""  # 使用服务端默认音色
    first_audio_timeout: float = 2.0
    packet_timeout: float = 2.0
    fallback_to_edge: bool = False  # 仅在未出声且远端暂不可用时，允许把回复文本发给 Edge
    startup_buffer_ms: int = 100  # 只在句首等到有这么长的音频，0 表示首包即播

    def __post_init__(self) -> None:
        if not self.token_env or not self.lang.strip():
            raise ConfigError("tts.remote requires token_env and lang")
        if not (0 < self.first_audio_timeout <= 60 and 0 < self.packet_timeout <= 60):
            raise ConfigError("invalid tts.remote.first_audio_timeout or packet_timeout")
        if type(self.startup_buffer_ms) is not int or not 0 <= self.startup_buffer_ms <= 60000:
            raise ConfigError("tts.remote.startup_buffer_ms must be an integer between 0 and 60000")


@dataclass
class TtsConfig:
    backend: str = "edge"  # edge | remote | none
    voice: str = "zh-HK-HiuMaanNeural"
    rate: str = "+0%"
    pitch: str = "+0Hz"
    cache_dir: str = ""  # 空 = <data_dir>/cache/tts
    timeout: float = 10.0
    remote: RemoteTtsConfig = field(default_factory=RemoteTtsConfig)


@dataclass
class SpeakerConfig:
    volume: float = 0.8  # 0 到 1 的增益（volume.* 意图改的就是它）
    blocksize: int = 320  # 20 ms
    latency: str = "low"


@dataclass
class DialogConfig:
    followup_seconds: float = 6.0  # 回答完后几秒内不用叫唤醒词；0 = 关
    followup_question_seconds: float = 10.0  # 动作明确要追问时的窗口
    earcons: bool = True
    thinking_beep_after: float = 1.5  # 思考超过几秒还没开口就提示一声
    turn_timeout: float = 120.0  # 思考多久没结果就放弃这一轮
    reprompt_on_empty: bool = True  # 没听清时再听一次
    slow_threshold: float = 3.0  # 说完到首包音频超过几秒算慢（打 slow 标记）
    wake_context_seconds: float = 1.5  # 唤醒时往前保存多少音频（做训练样本）


@dataclass
class JournalConfig:
    enabled: bool = True
    save_audio: bool = True
    keep_days: int = 30


@dataclass
class ApiConfig:
    enabled: bool = True
    host: str = "127.0.0.1"  # 给 catman（Docker 里）访问要改成 0.0.0.0
    port: int = 8766
    token_env: str = "CATMAN_IO_API_TOKEN"
    token_file: str = ""  # 空 = <data_dir>/api_token（首次运行自动生成）


@dataclass
class WeatherConfig:
    latitude: float | None = None
    longitude: float | None = None
    name: str = ""  # 报天气时念的地名


@dataclass
class ActionsConfig:
    weather: WeatherConfig = field(default_factory=WeatherConfig)
    http_timeout: float = 5.0


@dataclass
class Config:
    data_dir: str = "data"  # 日志、现场规则、缓存、模型都放这里
    audio: AudioConfig = field(default_factory=AudioConfig)
    wakeword: WakeWordConfig = field(default_factory=WakeWordConfig)
    vad: VadConfig = field(default_factory=VadConfig)
    asr: AsrConfig = field(default_factory=AsrConfig)
    live: LiveConfig = field(default_factory=LiveConfig)
    intent: IntentConfig = field(default_factory=IntentConfig)
    brain: BrainConfig = field(default_factory=BrainConfig)
    tts: TtsConfig = field(default_factory=TtsConfig)
    speaker: SpeakerConfig = field(default_factory=SpeakerConfig)
    dialog: DialogConfig = field(default_factory=DialogConfig)
    journal: JournalConfig = field(default_factory=JournalConfig)
    api: ApiConfig = field(default_factory=ApiConfig)
    actions: ActionsConfig = field(default_factory=ActionsConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    voiceprint: VoiceprintConfig = field(default_factory=VoiceprintConfig)

    def __post_init__(self) -> None:
        if self.voiceprint.enabled and not (self.voice.discovery_url or self.voiceprint.url):
            raise ConfigError("voiceprint requires voice.discovery_url or voiceprint.url")
        if self.voice.discovery_url and self.asr.remote.discovery_url:
            raise ConfigError("choose either voice.discovery_url or asr.remote.discovery_url")
        if not (self.voice.discovery_url or self.asr.remote.discovery_url or self.asr.remote.url):
            raise ConfigError("asr.remote requires a URL or discovery")
        if self.tts.backend == "remote" and not (self.voice.discovery_url or self.tts.remote.url):
            raise ConfigError("tts.remote requires a URL or voice.discovery_url")
        if self.tts.backend == "remote" and not 0 < self.tts.timeout <= 300:
            raise ConfigError("tts.timeout must be positive and at most 300 seconds")

    @classmethod
    def load(cls, path: str | Path | None) -> Config:
        if path is None:
            return cls()
        with open(path, encoding="utf-8") as f:
            raw: dict[str, Any] = yaml.safe_load(f) or {}
        return from_dict(cls, raw, where="<root>")

    # ---- 派生路径（都从 data_dir 出发，除非单独配置了）----
    @property
    def data_path(self) -> Path:
        return Path(self.data_dir)

    @property
    def rules_dir(self) -> Path:
        return Path(self.intent.rules_dir) if self.intent.rules_dir else self.data_path / "intent" / "rules"

    @property
    def cases_path(self) -> Path:
        if self.intent.cases_file:
            return Path(self.intent.cases_file)
        return self.data_path / "intent" / "cases.jsonl"

    @property
    def asr_model_dir(self) -> Path:
        return Path(self.asr.model_dir) if self.asr.model_dir else self.data_path / "models" / "asr"

    @property
    def live_fallback_enabled(self) -> bool:
        return not self.live.enabled and self.asr.backend == "remote" and self.asr.remote.fallback_to_live

    @property
    def hybrid_enabled(self) -> bool:
        return not self.live.enabled and self.asr.backend == "remote" and self.asr.remote.live_on_miss

    @property
    def uses_live(self) -> bool:
        return self.live.enabled or self.hybrid_enabled or self.live_fallback_enabled

    @property
    def tts_cache_dir(self) -> Path:
        return Path(self.tts.cache_dir) if self.tts.cache_dir else self.data_path / "cache" / "tts"

    @property
    def journal_dir(self) -> Path:
        return self.data_path / "journal"

    @property
    def api_token_path(self) -> Path:
        return Path(self.api.token_file) if self.api.token_file else self.data_path / "api_token"


def secret(env_name: str, *, required: bool = True, what: str = "") -> str | None:
    """从环境变量取密钥。缺了就报一句能看懂的错，而不是在 HTTP 401 里猜。"""
    value = os.environ.get(env_name)
    if value:
        return value
    if required:
        raise ConfigError(f"environment variable {env_name} is not set{f' ({what})' if what else ''}")
    return None


def websocket_proxy(host: str) -> str | None:
    """aiohttp 默认不会将 HTTPS_PROXY 应用于 wss，显式处理代理与 NO_PROXY。"""
    if proxy_bypass(host):
        return None
    proxies = getproxies()
    return proxies.get("wss") or proxies.get("https") or proxies.get("http")


# ---- 递归解析：嵌套 dataclass、未知键报错、标量类型检查 ----

_NoneType = type(None)


def from_dict(cls: type, data: Any, where: str):
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: expected a mapping, got {type(data).__name__}")
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - set(fields))
    if unknown:
        raise ConfigError(f"{where}: unknown keys {unknown}; allowed: {sorted(fields)}")
    hints = typing.get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for name, value in data.items():
        hint = hints[name]
        sub_where = f"{where}.{name}"
        if dataclasses.is_dataclass(hint) and isinstance(hint, type):
            kwargs[name] = from_dict(hint, value, where=sub_where)
        else:
            kwargs[name] = _check_value(value, hint, sub_where)
    return cls(**kwargs)


def _check_value(value: Any, hint: Any, where: str) -> Any:
    origin = typing.get_origin(hint)
    if origin in (typing.Union, types.UnionType):
        members = typing.get_args(hint)
    else:
        members = (hint,)
    for m in members:
        if m is _NoneType and value is None:
            return None
        if m is bool and isinstance(value, bool):
            return value
        if m is int and isinstance(value, int) and not isinstance(value, bool):
            return value
        if m is float and isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        if m is str and isinstance(value, str):
            return value
        if m is Any:
            return value
        m_origin = typing.get_origin(m)
        if (m is list or m_origin is list) and isinstance(value, list):
            return list(value)
        if (m is dict or m_origin is dict) and isinstance(value, dict):
            return dict(value)
    expected = " | ".join(getattr(m, "__name__", str(m)) for m in members)
    raise ConfigError(f"{where}: expected {expected}, got {type(value).__name__} ({value!r})")
