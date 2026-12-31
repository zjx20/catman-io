# AGENTS.md

面向在本仓库开发 catman-io 的 coding agent / 开发者。

## 这是什么

catman（https://github.com/zjx20/catman）的语音输入输出组件：粤语优先的语音助手软件栈，
跑在一台只有 CPU 的小主机上，音频设备自带远场拾音与降噪。Python 3.10/3.11。
整条流水线已经能跑：唤醒词「小貓人」→ silero 端点检测 → sherpa-onnx 粤语识别 → 三层意图
（YAML 规则 → LLM function calling → 对话模型 / delegate 给 catman）→ 动作 → edge-tts 合成 → 扬声器；
可按回合写日志、标 bad case，本机 HTTP API 让 catman 改规则并热加载。
`catman_io.stream` 还有一条 Gemini Live 路径，保留本地唤醒、端点、动作和 Edge TTS，跳过本地 ASR 与两个文本 LLM。

## 常用命令

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # 训练 / 测试需要，用 CPU 版
pip install -e ".[dev,train,audio,asr,tts,demo,live]"
catman-io setup [--asr]              # 下载 openWakeWord 基础模型（tests 需要）；--asr 再下识别模型（170 MB）
python scripts/wakeword_model.py pull   # 从 models/wakeword/<版本> 分支取唤醒词模型（代码分支里没有模型文件）
ruff check catman_io training tests && pytest -q
CATMAN_IO_NETWORK_TESTS=1 pytest -q -m network                   # 联网测试（edge-tts），默认跳过
CATMAN_IO_TEST_ASR_ROOT=data/models/asr pytest -q tests/test_asr.py  # 有识别模型时跑真识别

catman-io run -c config.yaml                          # 整条流水线；--wav in.wav --out out.wav 离线跑
catman-io webdemo -c config.live.yaml                 # /dialog 用浏览器麦克风测试 Gemini Live
catman-io asr -c config.remote.yaml 录音.wav           # HTTP 整句测试，远程服务见 deploy/sensevoice/
catman-io run -c config.hybrid.yaml                   # 远程识别后匹配粤语规则，落空后由 Live 接管
catman-io run -c config.remote.yaml --live-only       # 本次跳过 ASR，直接使用 Gemini Live
catman-io say -c config.voice.yaml -o demo.wav '早晨呀。'  # 配好统一发现后单独验收远端 TTS
pytest -q tests/test_gemini.py tests/test_live.py tests/test_live_memory.py  # 本机回环 WebSocket 和假事件，不用真实 API
pytest -q tests/test_live_stress.py                   # 压测驱动的离线测试
catman-io listen --wav tests/data/xxx.wav --no-asr    # 只跑唤醒 → 切句
catman-io intent parse "聽日會唔會落雨" / intent test / intent lint
catman-io journal list --bad / journal review
python -m training.wakeword all --config training/wakeword/configs/siu_maau_jan.yaml
```

## 约定

- 全栈音频统一 **16 kHz、单声道、int16，80 ms（1280 采样点）一帧**，常量在 `catman_io/audio/frames.py`。
- `catman_io/` 是装到目标机器的运行时包，核心依赖刻意很轻（numpy、openwakeword、onnxruntime、pyyaml、zhconv）；
  其余都是可选 extras：`audio`（sounddevice）、`asr`（sherpa-onnx）、`tts`（edge-tts、soundfile）、`demo`（aiohttp，
  网页 demo 与 HTTP API 都用它）；torch 只在 `[train]`。别把训练依赖引进运行时；新的重依赖放 extras 并在缺失时
  降级或给出安装提示。
- `training/` 不随包安装，用 `python -m training.wakeword ...` 从仓库根目录运行；产物在 `training/wakeword/work/`
  （gitignore），`install` 只是把导出复制到 `catman_io/wakeword/models/` 供本机测试。
- **模型版本管理**：模型二进制不进代码分支。每个版本一条 `models/wakeword/<版本>` 分支 = 训练它的代码提交 +
  一个提交（`catman_io/wakeword/models/*.onnx|json`、训练配置、`training/wakeword/work/<名字>/` 下的合成片段与
  export、配置里引用的真人录音目录；可重复下载的 `resources/` 和可重算的 `features/` 不进），根目录 `MODEL.md`
  是自动生成的版本说明。
  `catman_io/wakeword/models/VERSION` 写着代码推荐的版本，`scripts/wakeword_model.py pull` 只取模型文件（部分克隆），
  `publish v3 --notes ... --push` 发布新版本，`git checkout models/wakeword/v2` 可复现或重训。CI 也靠 `pull` 拿模型；
  没模型时相关测试自动跳过。合成验证集的数字不能代替真机测试（v1 合成集全面领先 v0，真机反而更差）；
  真人录音是最终裁判，v3 起 31 条真人录音进训练（四折交叉验证折外召回 100%，没加之前各配方只有 58%～71%）。
- 唤醒词模型文件名就是 openWakeWord 里的模型名（`siu_maau_jan.onnx` → `Detection.model="siu_maau_jan"`），
  旁边同名 `.json` 记录训练数据、评估结果和配置。正样本训练时右对齐到 2 秒窗口末尾，所以 `phrases.py` 里
  正样本只能加前缀不能加后缀；负样本文本绝不能包含唤醒词（`tests/test_phrases.py` 守着）。
  TTS 语速只到 ±20%（v1/v2 加到 +100% 在真人录音上反而更差），后处理只保留轻度重采样变速（`p_speed` 0.5、0.9～1.1），
  `p_tempo` 是 0：`augment.time_stretch`（WSOLA 变速不变调）只用在 `evaluate` 的快语速压力测试里。只差一个声调的近音短语
  （`phrases.NEAR_HOMOPHONES`）只合成来评估、不进训练：硬压它们会把同语速档的正样本一起压掉。
  真人录音放 `training/wakeword/real/<模型名>/positive/<说话人>/`（gitignore，publish 时随版本分支走），
  `data.extra_positive_dirs` 全部训练、`extra_positive_val_dirs` 只验证（每位说话人随机留几条），特征单独存成
  `features/extra_*.npy`；`evaluate` 的「real recordings」一栏是整条录音流式打分，最接近真机。
- **线程模型**（`pipeline.py`）：主线程跑帧循环，每帧过唤醒检测与 VAD，喂 `dialog.Dialog`（纯状态机，只有主线程碰）
  并执行它吐出的命令；worker 线程做识别 / 应答 / 合成，通过事件队列汇报；Speaker 自带写线程；API 在自己的 loop 线程。
  回合有 `gen` 代号与 `cancelled` 标志，`speaker.say(pcm, gen)` 丢弃过期回合的音频——打断靠这个，别绕过它。
  `--wav` 模式时钟是"帧数 × 80 ms"，等 worker 时按真实节奏喂帧。测 Live 实际延迟加 `--realtime`。
- **远程 ASR** 选择 `asr.backend: remote`，客户端依赖 `[remote]`，服务独立部署，接口见
  `deploy/sensevoice/README.md`。只推送 `Endpointer.take_audio()`，收口补齐末帧。提前结果不进入规则、动作、
  日志或字幕，须等 `Transcribe` 确认是完全相同的一句。重新唤醒可能复用同一个 Turn，要检查端点代次。
  `run`、`listen`、网页对话启动时调用 `RemoteRecognizer.start()`，退出时 `close()`。`voice_transport.py`
  独占 I/O 线程、事件循环与长连接，空闲仍接收心跳。按句串行，采用最终结果后发送 `reset`，收到 `ready`
  才能发下一句，取消未完成的句子要丢弃该连接。配置 `discovery_url` 时，每次重连须重新发现直连地址。
  发现、HTTP 与 WebSocket 只用同一 Bearer，禁用代理和重定向。用 `pytest -q tests/test_remote_connection.py`
  验证，不需要真实令牌或公网服务。
  使用原版 SenseVoice 自动判语种，默认新指令只接受 `yue`。直接开启 Live 会跳过远程 ASR。
  `asr.remote.fallback_to_live` 默认为关，`config.remote.yaml` 显式开启。仅对话流水线在 `RemoteUnavailable`
  且 VAD 收口后把本句 `turn.audio` 交给 Live，显式指定 `fallback_url` 时先向它补发一次 HTTP。
  `asr.remote.live_on_miss` 独立控制混合模式，默认关，`config.hybrid.yaml` 显式开启。先尝试本机补槽和
  粤语规则。非粤语或规则未命中的非空结果由应答器返回 `LiveHandoff`，不调用文本模型、不开影子请求。
  `tutor` 模式跳过规则动作。接管后免唤醒跟进和插话直接流给 Live，重新唤醒或窗口结束恢复远端。
  空转写、鉴权或协议错误、取消、动作失败都不能触发切换。双端失败播随包的 `tts/unavailable.wav`，
  遵守回合 gen 与取消。回归用 `pytest -q tests/test_remote_fallback.py tests/test_webdemo.py`。
- **Voice** 的 `voice.discovery_url` 是可选的外部网关。远程 ASR、TTS 和可选声纹共用一个 `VoiceDiscovery`
  和一个 Bearer，各自保持独立的 WebSocket。网关契约和服务端扩展见 `deploy/voice/README.md`。
  旧 `asr.remote.discovery_url` 只接受原版 SenseVoice。统一发现时，模型标识与对应连接的发现结果核对。
  `tts.backend: remote` 逐包播放，取消后等终态再复用，否则丢弃连接。`tts.remote.fallback_to_edge` 默认关闭，
  只在明确启用、本句尚未提交音频且遇到临时故障时转发。设备无须安装推理库。测试用
  `pytest -q tests/test_voice_discovery.py tests/test_remote_tts.py tests/test_tts_server.py`。
- **声纹**（`voiceprint/`）默认关闭。真实唤醒在提示音前异步发起一次，手动唤醒按访客处理。
  `Turn.wake_session` 按唤醒绑定，插话和跟进沿用，不能从当前全局用户推断旧回合归属。
  按最终采用的 `RemoteStream.received_at`、故障接管决定或纯 Live 首包锁定，不能等待或事后补认。
  `services.speaker` 仅提取向量，成员和记忆在设备本地。档案操作只能从 ASR 专用分支或本机 CLI 进入，
  不注册为普通意图、动作或工具。登记采样不走 ASR、Live 或日志。访客禁用个人存储与记忆工具。
  见 `docs/voiceprint.md`，回归用 `pytest -q tests/test_voiceprint*.py`。
- **Live**（`stream/gemini.py`、`bidi.py`、`session.py`、`tools.py`）在 `--live-only`（等效于 `--live`）、`live.enabled`
  或已启用的混合对话或故障切换首次接管时读取密钥。
  默认 `gemini-4-live` 走 BidiGenerateContent，`bidi.py` 把客户端和服务端消息转换成会话层事件。
  显式选择 `gemini-live-1` 时走 Live Interactions。两者不可混用握手格式或自动切换。
  `api_key_env` 指向环境变量，其次读对应的 `*_FILE`，默认还可读当前目录的 `gemini-aistudio-apikey.txt` 原文。
  禁止输出密钥、请求头和原始服务端错误。Live 使用 `aiohttp`（`live` 扩展），遵守 HTTPS_PROXY 和 NO_PROXY。
  只发送端点已确认的 PCM，流式时收口补齐尾帧，不能发送 `wake_audio`。直接使用 Live 时待机只保活，达到
  `idle_seconds` 断开。发完 `activity_end` 后不能自动重试动作。扬声器只播配置的 TTS，模型的音频直接丢弃。
  `max_turns: 0` 默认不按轮数换连接。Gemini 4 Live 使用服务端滑动窗口。
  `history_turns` 和 `history_chars` 管意外换连接时保留的文字。只保留已完成的轮次，
  临时断网保留历史，待机到期或结束会话清空。用量事件不含原始数据，不要把各轮 `promptTokenCount` 累加当作 TPM。
  `live.memory.enabled` 独立控制 `stream/memory.py` 的文字记忆，基础配置关闭，`config.live.yaml` 开启。
  已完成的语音问答写 `<data_dir>/history.jsonl`，按天和字节清理。`history_search` 用关键词或 RE2 正则返回有限片段。
  `memory_update` 修改 `memories.jsonl` 的短期和长期记忆，修改长期或删除必须有本轮明确请求，不能从历史推断授权。
  只在建连时通过静默历史通道发送有效记忆和少量近期聊天，明确标注只供参考，禁止拼入系统提示或执行旧要求。
  重连优先用当前会话的已完成回合，磁盘聊天不能用于补槽。查询或修改记忆后同轮只可答复。
  本机在工具边界复核语种、请求类型、练习语境、有效参数和次数。沉浸模式新指令须由模型确认为粤语。
  只有本机工具缺参追问后，紧接着的免唤醒答话可以用普通话补所问的单个结构化参数，仍须模型调用原工具。
  `PendingSlot` 只留在当前连接，不从历史或口头追问恢复。不得靠转写命中规则直接执行动作。
  对待确认的操作，必须由模型单独调用 `confirm_action`，本机还要核对这一句是明确答复。
  测试默认走假服务，真实连接会消耗 API 项目额度。详见 `docs/live.md`。
- **意图规则**：模式写在归一化后的文本上（`intent/normalize.py` 转香港繁体、小写，保留小数点和百分号），`{槽位}` 展开成命名组，
  `{tail}` / `{polite}` 是宏；每个意图的 `examples` 必须全部命中本意图（`RuleSet.lint`），`negatives` 不得命中。
  内置规则在 `catman_io/intent/rules/builtin.yaml`，现场规则在 `<data_dir>/intent/rules/*.yaml`（同名覆盖，热加载）。
  改内置规则要同时跑 `catman-io intent lint` 与 `pytest tests/test_rules.py`。新意图会自动变成 LLM 层的工具。
  `slots` 里不带 `?` 的槽位是必填：命中了但没说，`ActionRegistry.run` 不执行动作，先按意图的 `ask`（没写就按类型默认，
  `slots.ASK`）返回 `ActionResult(say="要計幾耐呀？", followup=True, ask="duration")`；动作也可以自己返回 `ask`。
  `responder` 把追问记在 `ctx.state["pending"]`（30 s 内、只给一次机会），下一句交给 `RuleSet.fill`：用槽位类型的模式片段
  搜索被问的槽位，其它还缺的也顺带填（「聽日七點半」一句填 date 和 time），有收获就带着槽位重跑同一意图
  （`tier="followup"`，还缺就再问下一个），一个都没填到才正常路由。
- **操作确认**：规则、文字 LLM 和 Live 在执行前共用 `actions/confirmation.py`。新增会改变状态的技能时检查是否需要先复述。
  缺参先追问，参数齐全才提议。待确认期间不要执行动作、套用成功话术或写 `action_ok`。只允许当前会话紧接着的
  免唤醒答复确认一次，按原参数快照执行。改口要重新提议，重连、打断、超时不得恢复。回归用 `tests/test_confirmation.py`。
- **日志字段**：`journal/__init__.py:build_record` 是唯一的字段来源；标记逻辑在 `journal/flags.py`，加新标记要同时加进
  `BAD_FLAGS` / `FLAG_HELP` 并补一个 `tests/test_journal.py` 用例。日志行的 `kind` 是行类型（turn / amend），回合类型叫 `turn_kind`。
- **HTTP API**（`api/server.py`）是给 catman 的合同：路由与语义写在模块顶部注释里，改了要同步
  `integrations/catman/skills/catman-io/SKILL.md`。PUT 规则必须过 lint 与全部用例才落盘。
- 配置：`config.py` 递归解析、未知键报错、密钥只经 `*_env`（`secret()` 用时读取）；新 section 要同步 `config.example.yaml`。
- 文档、注释、提交信息用中文；README 面向使用者，不提具体硬件型号。日志与异常信息用英文。
- 测试不需要麦克风 / 扬声器 / 网络：假识别、假合成、`ListOutput` 扬声器、注入的 HTTP transport；
  标 `network` 的默认跳过；真识别测试靠 `CATMAN_IO_TEST_ASR_ROOT`。`tests/test_webdemo.py` 有检查前后端消息类型一致的测试
  （两个页面：`/` 唤醒词测试走 `server.py` 的 `/ws`，`/dialog` 对话 demo 走 `dialog.py` 的 `/ws/dialog`，后者是一条
  注入了浏览器音频进出的 `VoicePipeline`，音频按实时节奏回送、`Speaker.stop()` 会叫浏览器清掉排队的音频）。

## 排查

- `catman-io devices` 报 PortAudio not found：`apt install libportaudio2`。
- edge-tts 在代理 / 自签 CA 环境下证书报错：设置 `SSL_CERT_FILE` 指向 CA bundle，`tts/edge.py` 与训练的 `tts.py` 都尊重它。
- Python 3.12+ 装不上 openwakeword：是它依赖的 tflite-runtime 没有轮子，用 3.11。
- `intent.llm.enabled` 打开但启动就报 `CATMAN_IO_LLM_API_KEY is not set`：故意的，密钥缺失要早失败。
- Live 报 `rate limit` 时遵守返回的冷却时间。AI Studio 网页与 API 项目限额可能不同，不要循环重试。
  `python -m scripts.live_stress` 使用真实项目额度，只提供模拟工具，不加载现场规则或操作设备。
- catman 在 Docker 里连不上 API：`api.host` 要是 `0.0.0.0`，容器里用 `http://host.docker.internal:8766`。
