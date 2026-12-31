# catman-io

[catman](https://github.com/zjx20/catman) 的**语音输入输出**组件：一套**以粤语为前提**的智能语音助手软件栈。
它面向已经做好远场拾音和降噪的音频设备，负责后面的一切——把处理过的音频变成"唤醒 → 听懂 → 回应"，
运行在一台只有 CPU 的小主机上。

支持三种对话模式，都在本机检测唤醒词、判断句子边界、执行动作和控制扬声器。

- **[混合对话](config.hybrid.yaml)** 先让远程 SenseVoice 识别。常用粤语指令命中设备规则就直接执行。
  其他有效语音交给 Gemini Live 听原声，后续免唤醒对话直接流给同一 Live 会话。
- **Gemini 4 Live 粤语沉浸模式**适合内存紧张的小主机。唤醒后边听边发送原声，普通话指令先教粤语说法，
  收到粤语指令再调用本机工具。本机追问参数时，可以直接用普通话补答，例如「三分钟」。
  支持插话和连续调用工具。默认用 Edge TTS 的香港粤语音色，也可换用[自建合成服务](deploy/voice/README.md)。
- **转写与规则模式**可用本地 SenseVoice / WeNet 或 [VPS 上的 SenseVoice](deploy/sensevoice/README.md)。
  转写后在本机匹配 YAML 规则，按需接入文本模型和 catman。VPS 不可用时可以自动切换到 Gemini Live。

三种模式都可以选用[唤醒声纹和个人记忆](docs/voiceprint.md)。设备把「小貓人」片段发给自建 Voice，
在本机比对成员模板。首次识别或 Live 首包赶不上就按访客继续。同一次唤醒中的插话沿用发起人，
下一次唤醒重新判断。默认关闭。

```
拾音设备 ─► 采集(16 kHz · 80 ms/帧) ─► 唤醒词「小貓人」 ─► 端点检测(silero VAD) ─► 粤语识别(SenseVoice)
                                                                                        │
              扬声器 ◄─ 合成(Edge / 远端) ◄─ 应答 ◄─┬─ ① 规则（YAML，零延迟）◄──────────┘
                 ▲                                  ├─ ② LLM function calling（约 1 s）
                 │                                  ├─ ③ 对话模型（流式）
              提示音、打断、免唤醒跟进               └─ delegate → catman（结果走微信）
                                                            │
                                     回合日志 → 自动标记 bad case → HTTP API → catman 改规则 → 热加载
```

| 模块 | 职责 | 状态 |
|---|---|---|
| `catman_io.audio` | 采集 / 帧工具，全栈统一 16 kHz 单声道、80 ms 一帧 | ✅ |
| `catman_io.wakeword` + `training/wakeword` | 粤语唤醒词「小貓人」检测与训练流水线 | ✅ 可用，持续改进 |
| `catman_io.vad` | silero VAD + 端点检测（何时开口、何时说完） | ✅ |
| `catman_io.asr` | 本地 SenseVoice / WenetSpeech-Yue，远程 SenseVoice 与提前识别 | ✅ |
| `catman_io.voiceprint` | 远程 CAM++ 提取声纹、本机成员管理、按唤醒隔离 Live 记忆 | ✅ |
| `catman_io.intent` | 三层意图：规则 → LLM → 落空；归一化、槽位、回归用例 | ✅ |
| `catman_io.actions` | 内置动作（報時 / 計時 / 音量 / 天氣…）与通用 http 动作 | ✅ |
| `catman_io.brain` | 对话模型（OpenAI 兼容端点，流式，短期记忆）；catman 客户端 | ✅ |
| `catman_io.tts` | Edge 或远端流式合成、可打断的扬声器、提示音 | ✅ |
| `catman_io.dialog` / `pipeline` | 对话状态机与整条流水线（`catman-io run`） | ✅ |
| `catman_io.journal` / `api` | 回合日志、bad case 标记、复盘包、给 catman 的 HTTP API | ✅ |
| `catman_io.webdemo` | 浏览器页面：测唤醒词、收集录音样本；对话 demo 页用浏览器麦克风与扬声器跑整条管线 | ✅ |
| `catman_io.stream` | Gemini Live 原声推流、粤语教学、工具调用、打断和多轮对话 | ✅ |

## 快速开始

需要 Python 3.10 或 3.11（openWakeWord 依赖的 tflite-runtime 没有更高版本的轮子）。

### Gemini Live 和浏览器麦克风

默认用 `gemini-4-live`。在项目根目录将 AI Studio 的原始密钥保存为 `gemini-aistudio-apikey.txt`，只放一行密钥。
也可以用环境变量 `GEMINI_API_KEY` 或 `GEMINI_API_KEY_FILE` 指定密钥或文件路径。

```bash
pip install -e ".[live,tts,demo]"
catman-io setup
python scripts/wakeword_model.py pull
export HTTPS_PROXY=http://127.0.0.1:8001   # 需要代理时填写本机 HTTP 代理的实际端口
catman-io webdemo -c config.live.yaml
```

打开 [对话页](http://127.0.0.1:8765/dialog)，点「开始」，允许麦克风访问。叫「小貓人」或按「按钮唤醒」。
可以先用普通话说「帮我计时十分钟」，听完示范后改用粤语说「唔該幫我計五分鐘呀」。
听到复述五分钟后直接说「確認」才会开始计时，想改时长可以说「改做三分鐘」。
页面会显示字幕、实际调用的工具和响应耗时。要用本机声卡，再装 `audio` 扩展，运行
`catman-io run -c config.live.yaml`。已有 USB 试用环境可以用 [SSH 启动脚本](deploy/live/README.md)。

[Live 配置](config.live.yaml)开启了[文字记忆](docs/live.md#文字记忆)。聊天历史存入 `data/live/history.jsonl`，
最多 30 天、1 MiB。短期和长期记忆单独存入 `data/live/memories.jsonl`。默认同一目录的使用者共享明文记录。
启用声纹后只使用当前成员目录，访客没有个人历史和笔记。
新会话会把有效记忆和近 24 小时内最多 3 轮聊天发给 Google 供参考。查询历史时还会发送匹配片段。
`live.memory.recent_turns: 0` 可关闭近期聊天的自动导入，`live.memory.enabled: false` 可停用两份文件和记忆工具。
回合日志、录音保存和本地管理 API 默认关闭。浏览器音频会持续传到运行
catman-io 的主机做唤醒判断，主机只把唤醒后的语句、插话和跟进语音送给 Google，合成文字会发给
Microsoft。详见 [Live 使用说明](docs/live.md)，包括模式选择、配额、缓存、调试和误识别限制。

### 把 SenseVoice 放到 VPS

在 VPS 上运行 `./deploy/sensevoice/up`，按[部署与接口说明](deploy/sensevoice/README.md)配置密钥和 SSH 隧道或 HTTPS。
服务默认按可用逻辑 CPU 数设置推理线程。在 VPS 的 `deploy/sensevoice/.env` 可配置 `ASR_THREADS=auto` 或固定值，例如 `ASR_THREADS=2`。
在 Catman 设备上使用[远程配置](config.remote.yaml)，无需安装 sherpa-onnx 或下载 ASR 权重。

```bash
pip install -e ".[remote,live,audio,tts,demo]"
export GEMINI_API_KEY_FILE=/path/to/gemini-aistudio-apikey.txt  # 只放原始密钥，供切换时使用
catman-io setup
python scripts/wakeword_model.py pull
catman-io asr -c config.remote.yaml tests/data/negative_weather_wanlung.wav
catman-io run -c config.remote.yaml
```

**先升级服务端再升级客户端。** 设备启动时建立一条 WebSocket，空闲时用心跳保活，每句话之间重置音频。
实例地址会改变时，把 `asr.remote.discovery_url` 设为固定入口，例如 `https://gateway.example.com/asr/endpoint`。
客户端在建连和重连时发现直连地址。留空时使用 `asr.remote.url`。[地址发现及固定入口兜底](deploy/sensevoice/README.md#地址发现)

有效语音边说边上传，停顿约 240 ms 后开始识别。仍等 VAD 确认说完才使用结果，继续说话会让旧结果作废。
默认只执行判为粤语的新指令，普通话会收到用粤语重说的提示。需要示范粤语说法时可开启混合对话。

[远程配置](config.remote.yaml)已启用 `asr.remote.fallback_to_live`。本句遇到断线、超时或服务不可用时，
设备将本句完整原声交给 Google 的 Gemini Live，后续免唤醒对话沿用同一会话。重新唤醒会再试 VPS。
两端都不可用时，本机播放「而家連唔到語音助手，等陣再試吖。」无需联网合成。
已有配置需显式加上 `asr.remote.fallback_to_live: true`，保持 `live.enabled: false`。
将 `asr.remote.fallback_to_live` 设为 `false` 可关闭故障切换。[触发条件、超时与日志](deploy/sensevoice/README.md#故障切换)

### 在 VPS 上部署粤语语音合成

已有 ASR 服务时运行 `./deploy/pokka/up` 单独部署 Pokka。在新 VPS 上可用 `./deploy/voice/up`
[同时启动 SenseVoice 和 Pokka](deploy/voice/README.md)。两个服务分容器运行，默认端口分别为 8767 和 8768。

Pokka 使用粤语 `yue` 和女声 `ko-f`，按包返回 16 kHz 单声道音频。见[部署、生成试听 WAV 和 WebSocket 协议](deploy/pokka/README.md)。
已有 Voice 统一发现入口时，可以在开发机[输入文字试听、用 SenseVoice 回听或导出离线 HTML](deploy/voice/README.md#浏览器试听)。
设备上设 `tts.backend: remote` 后，规则、闹钟和 Live 回复都通过同一条合成长连接逐句播报。
可以单独配置 `tts.remote.url`，也可以用[统一发现配置](config.voice.yaml)让设备通过一个受信网关取得两条直连地址。
后者需要网关实现 [Voice 发现协议](deploy/voice/README.md#统一发现)。默认仍用 Edge。

```sh
pip install -e ".[remote,audio]"
export CATMAN_IO_VOICE_TOKEN_FILE=/mnt/usb/catman-io/voice.token  # 文件只有令牌本身
# 先在 config.voice.yaml 里替换网关地址
catman-io say -c config.voice.yaml -o demo.wav '早晨呀。今日想學邊句廣東話呀？'
catman-io asr -c config.voice.yaml demo.wav
catman-io run -c config.voice.yaml
```

服务端可按相同协议更换识别或合成提供方，设备按发现结果核对模型标识。
远程 TTS 默认只把确定要说的文字发给所选服务。`tts.remote.fallback_to_edge` 默认关闭，开启后需再装 `[tts]`。

### 让 SenseVoice 处理常用指令，Gemini Live 接手对话

沿用上述依赖、ASR 地址和令牌。在远程配置里加 `asr.remote.live_on_miss: true`，保持 `live.enabled: false`，
或在[混合配置](config.hybrid.yaml)中填好识别服务地址后运行以下命令。

```bash
catman-io run -c config.hybrid.yaml
catman-io webdemo -c config.hybrid.yaml  # 浏览器试用，打开 /dialog
```

| 场景 | 处理方式 |
|---|---|
| 唤醒后说粤语「而家幾點」 | SenseVoice 判为粤语且本机规则命中，直接报时。该句原声不会发给 Google |
| 粤语「幫我計五分鐘」，听完复述说「確認」 | 规则命中和确认都在本机处理，计时从确认时开始 |
| 唤醒后说普通话「现在几点」 | Gemini 听完整原声，示范粤语说法 |
| 紧接着用粤语问「而家幾點」 | 直接流给同一个 Gemini 会话，由工具读取本机时间 |
| 问规则未覆盖的问题 | 断句后把原声交给 Gemini，按需调用工具或用粤语回答 |
| 再叫「小貓人」、跟进超时或闹铃响起 | 结束接管，下次唤醒重新从 SenseVoice 开始 |

问时间也可以说「請問依家幾多點鐘呀」「幫我睇吓而家幾點」「家陣幾點喇」。
命中 `time.now` 后，设备按本机时区读取当前时间，用粤语回答，例如「而家下晝兩點零五分。」
问其他城市的时间、问几点下班或同时问日期，会留给 Gemini 处理。

混合配置允许在 ASR 故障时切到 Live，并单独在 `data/hybrid` 保存 Live 文字记忆。
新会话向 Google 发送有效记忆和少量近期聊天供参考。规则处理的回合不写入 Live 聊天历史。
详见[混合对话与原声范围](docs/live.md#混合对话)。

要临时跳过 ASR，保留原配置，加 `--live-only` 即可。启动时只需 Gemini 密钥，无需 VPS 令牌。

```bash
catman-io run -c config.remote.yaml --live-only
catman-io webdemo -c config.remote.yaml --live-only
```

下次启动去掉该参数就恢复 VPS 优先。要长期只用 Gemini Live，将配置里的 `live.enabled` 设为 `true`。

### 本地识别

```bash
pip install -e ".[audio,asr,tts,demo]"   # audio 要系统有 PortAudio（apt install libportaudio2）
catman-io setup --asr                    # 下载 openWakeWord 基础模型（5 MB）和粤语识别模型（约 170 MB）
python scripts/wakeword_model.py pull    # 从 models/wakeword/<版本> 分支取「小貓人」唤醒词模型（约 200 KB）
cp config.example.yaml config.yaml       # 按需改：设备、经纬度（天气）、LLM 端点……
export CATMAN_IO_LLM_API_KEY=...         # 开了 intent.llm / brain.llm 才需要
catman-io run -c config.yaml
```

对着麦克风说「小貓人」，听到提示音后说话：「而家幾點」「幫我計十分鐘」「聽日會唔會落雨」「大聲啲」，
或者随便聊。回答期间再叫「小貓人」可以打断；回答完几秒内不用叫唤醒词可以接着说。

不想插麦克风也能整条跑：`catman-io run --wav 录音.wav --out 回复.wav`。

## 命令一览

| 命令 | 用途 |
|---|---|
| `catman-io run` | 整条流水线（`--wav/--out` 用文件代替麦克风 / 扬声器；`--no-tts`、`--no-asr`、`--no-api`） |
| `catman-io run --live-only` / `catman-io webdemo --live-only` | 跳过本地和远程 ASR，直接用 Live。原参数 `--live` 等效。`--no-asr` 会同时停用 ASR 和 Live |
| `catman-io listen` | 只跑前半段：唤醒 → 切句 → 存 WAV → 识别，在设备上调阈值用 |
| `catman-io wake` / `wake-file` / `webdemo` | 唤醒词：实时仪表 / 离线检测 / 浏览器页面 |
| `catman-io asr 录音.wav` | 试识别器（`--backend sensevoice\|wenet_yue\|remote`） |
| `catman-io say "你好"` | 试合成与扬声器（`-o out.wav` 写文件） |
| `catman-io intent parse "聽日會唔會落雨"` | 看一句话命中哪条规则（`--llm` 也问一次模型） |
| `catman-io intent test` / `lint` / `list` | 跑回归用例 / 检查规则 / 列意图 |
| `catman-io journal list --bad` / `show` / `review` | 看回合日志、bad case 复盘 |
| `catman-io flywheel export` / `nudge` / `ack` | 导出复盘、叫 catman 来处理、记游标 |
| `catman-io setup [--asr NAME] [--list-asr]` / `devices` | 模型与设备 |

## 转写后的响应流程

一句「查天气」从说完到听见第一个字，大头在端点检测的尾静音（0.6 s）、识别（取决于 CPU 和句长）和
合成首包，不在意图判断。所以：

- 规则命中后直接执行动作，使用 Edge 时会在启动阶段预先合成固定短语并缓存；
- 只有规则没中才问 LLM，一次 function calling，超时（默认 4 s）就落到对话模型；
- 对话模型流式回答，第一句到了就开口；思考超过 1.5 s 先给一声提示音；
- 回答完后几秒是免唤醒的跟进窗口，播报中随时可用唤醒词打断。

三层意图：

| 层 | 做什么 | 延迟 | 何时用 |
|---|---|---|---|
| ① 规则 | `catman_io/intent/rules/builtin.yaml` + 现场 `data/intent/rules/*.yaml`，粤语归一化 + 槽位解析 | ~0 | 每句先过 |
| ② LLM | OpenAI 兼容端点一次 function calling，工具由规则文件生成 | ~1 s | 规则没中且配了 `intent.llm` |
| ③ 大脑 | `brain.llm` 对话模型流式回答；`delegate` 把任务交给 catman | 秒级 | LLM 判为闲聊 / 任务 |

内置意图：報時、日期、計時（含到点提醒）、音量、靜音、停、再講、幫助、天氣（Open-Meteo，免 key）。
新技能只改 YAML（`http` 动作能调任何 REST 接口，例如 Home Assistant），LLM 层自动拿到对应工具。
规则里不带 `?` 的槽位是必填，缺了先按 `ask` 里的话问。答话里顺带说了别的槽位也一起收下，
例如问「邊日呀？」时答「聽日七點半」就不用再问几点。

### 哪些操作会先确认

| 处理方式 | 技能 |
|---|---|
| 直接回答或执行 | 报时、日期、天气、帮助、重播、停止播放、静音、调大或调小一档、查聊天历史 |
| 先复述再等确认 | 设置计时器、取消正在运行的计时器、指定音量百分比、委派给 catman、写入型 HTTP 动作 |
| 先确认操作类型 | Live 中用户明确要求的新增、修改和删除记忆。不会在确认时朗读私人笔记，自动记录短期进度不受影响 |

| 你说 | 小貓人回答 | 计时器 |
|---|---|---|
| 幫我計時 | 要計幾耐呀？ | 等时长 |
| 五分鐘 | 要幫你計五分鐘，確認開始嗎？ | 未启动 |
| 改做三分鐘 | 要幫你計三分鐘，確認開始嗎？ | 未启动 |
| 確認 | 好，三分鐘後叫你。 | 从现在起计三分钟 |

听完复述，在 `dialog.followup_question_seconds` 内直接回答「確認」「好呀」或「唔使」。
说「取消」只会放弃正在询问的操作，不会动已有计时器。「再講一次」会重播问题。
要取消正在运行的计时器，说「取消計時器」，听清取消范围后再说「確認」。目前会取消全部计时器。
超时、重新唤醒、打断、换话题或切换到新连接，都会让旧提议失效。关闭追问窗口时，需确认的操作不会执行。

规则、文字 LLM 和 [Gemini Live](docs/live.md#操作确认) 共用确认策略。现场 HTTP 动作默认只有
`GET` 和 `HEAD` 免确认。如果某个查询接口实际会操作设备，请在它的 `action` 里写 `confirm: true`。
语音确认用于核对听到的操作和参数，不能验证说话人身份。

## 意图规则

```yaml
version: 1
intents:
  - name: timer.set
    description: 設定倒數計時
    slots: {duration: duration}               # 槽位类型：number / duration / time / date / percent / room / text；带 ? 可选
    ask: {duration: 要計幾耐呀？}               # 必填槽位没说时的追问语；不写就按类型默认问法
    examples: ["幫我set個十分鐘嘅timer", "三個字之後叫我"]   # lint 要求全部命中本意图
    patterns:
      - "^{polite}(?:set|較|校)(?:一)?個?{duration}(?:嘅)?(?:timer|鬧鐘){tail}$"
    action: builtin.timer
```

模式用归一化后的小写、香港繁体文本匹配，去除标点时保留百分号和数字中的小数点。`{tail}` / `{polite}`
是语气词与客气话的宏，槽位解析照顾香港说法（三個字 = 15 分鐘、三點三 = 3:15、下星期三）。
现场规则放 `data/intent/rules/site.yaml`（同名意图覆盖内置），运行中改了会自动重新加载；
`catman-io intent test` 用 `data/intent/cases.jsonl` 的回归用例守着旧行为。

## 飞轮：bad case 自动收集，catman 来改

每回合写进 `data/journal/`（文本、意图、回复、延迟、音频），自动打标记：规则没中但 LLM 判出了意图、
用户马上重说或否定、误唤醒、识别为空、太慢……`catman-io run` 内嵌一个本机 HTTP API，catman 的助手按
[integrations/catman/skills/catman-io/SKILL.md](integrations/catman/skills/catman-io/SKILL.md) 定期
拉复盘、改 `site.yaml`、干跑回归、写回（自动 lint + 跑用例，过了才生效）。
说明见 [docs/flywheel.md](docs/flywheel.md)，接法见 [integrations/catman/README.md](integrations/catman/README.md)。

## 粤语识别

用 [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) 跑离线 int8 模型，整句进文本出。
用 edge-tts 合成的 30 句粤语指令（三个音色）实测，2 线程：

| 模型（`catman-io setup --asr 名字`） | 字错率 | RTF | 说明 |
|---|---|---|---|
| `sense-voice-2025-09`（默认） | 4.3% | 0.058 | SenseVoice-Small，用 2.18 万小时粤语微调；不出标点 |
| `sense-voice-2024-07` | 3.4% | 0.058 | 原版，`use_itn` 可出标点 |
| `wenet-yue-2025-09` | 4.7% | 0.030 | 粤语专用 CTC，最小最快 |

错误集中在英文词（set / timer / catman）和语气词写法，归一化后不影响规则匹配。真人真环境会打折扣，
`catman-io listen` 可以在设备上边听边看识别结果。

## 唤醒词：「小貓人」

唤醒词是粤语的**「小貓人」**（siu2 maau1 jan4，简体写作"小猫人"）。检测基于
[openWakeWord](https://github.com/dscripka/openWakeWord)：它的 melspectrogram + 语音嵌入模型把音频变成
每 80 ms 一帧的 96 维特征（约 2.4 MB，两个 ONNX），我们只训练最后那个几十 KB 的小分类器。

**减少待机 CPU 占用**。运行 `run`、`listen`、`wake` 或网页对话页 `/dialog` 时，待机阶段默认先用
Silero 每 80 ms 判断一次有没有人声。概率达到 `wakeword.gate_threshold`（默认 0.1）后，唤醒模型
从前 400 ms 的音频开始补听，连续安静 2 秒后暂停。附近一直有人说话时，节省的算力会少一些。
对话期间仍逐帧检测唤醒词，切句和免唤醒跟进沿用每 40 ms 一次的人声检测。

如果远处轻声叫唤时容易漏掉，可以调低 `wakeword.gate_threshold`，或设为 `0` 恢复持续检测。
`wakeword.vad_threshold` 是打分后的额外过滤，默认关闭。比较唤醒模型的原始分数可用 `wake-file`
或网页唤醒词测试页 `/`，这两处不做前置人声筛选。

openWakeWord 官方的训练流程只支持英语，本仓库把它改成了粤语版：正样本用 edge-tts 的三个粤语音色按
语速 × 音高 × 前缀展开；对抗负样本按粤拼手写（小貓 / 貓人 / 小狗人 / 燒貓人 / 小朋友…）；普通负样本是
日常粤语句子加少量普通话、英语，再混入 openWakeWord 预计算的通用音频负样本；增强用纯 numpy/scipy
（变速、混响、噪声、人声嘈杂、滤波、失真）；训练沿用 openWakeWord 的策略。详见
[training/wakeword/README.md](training/wakeword/README.md)。

**模型有版本，不放在代码分支里。** 每个版本一条 `models/wakeword/<版本>` 分支，里面是训练它的那份代码、
模型文件（`catman_io/wakeword/models/siu_maau_jan.onnx` + 同名 `.json`，约 200 KB）、训练用的合成片段与真人录音
和一份自动生成的说明 `MODEL.md`；`catman_io/wakeword/models/VERSION` 写着当前代码推荐的版本。

```bash
python scripts/wakeword_model.py list      # 有哪些版本
python scripts/wakeword_model.py pull      # 取推荐版本（或 pull v0 指定版本）到 catman_io/wakeword/models/
python scripts/wakeword_model.py show v2   # 看某个版本的训练配置、评估与真机备注
```

| 版本 | 正样本语速 | 后处理变速 / 真人录音 | 合成验证集召回@0.5（干净 / 1.5 倍速） | 真人录音召回@0.5 | 真机 |
|---|---|---|---|---|---|
| v0 | -20% ～ +20% | 重采样 0.9～1.1 | 88.0% / 60.0% | 71%（31 条） | 慢速、正常语速可用，说快了漏 |
| v1 | -20% ～ +100% | 重采样 0.85～1.3 | 92.6% / 88.6% | 58% | 中等语速比 v0 差，快语速没明显改善 |
| v2 | -20% ～ +100% | 无；近音短语不再作为负样本 | 100% / 89.1% | 58% | 不理想 |
| v3 | -20% ～ +20% | 重采样 0.9～1.1；真人录音 31 条（23 训练 / 8 验证，权重 8） | 100% / 96.1% | 留出 8 条 100%；四折交叉验证 100% | 待测 |

各版本日常句子误接受 ≤ 1%、通用音频每小时误唤醒 ≤ 0.19 次（阈值 0.5）。合成验证集上的数字并不能代替真机：
v1、v2 在合成集上全面领先 v0，真人录音上反而更差——把 TTS 语速加到 +100% 并没有换来真人快说的召回，只是把正常语速的
正样本稀释了。v2 解决的是另一件事：「小貓銀」「燒貓人」这类只差一个声调的近音负样本，小分类器分不开，硬压它们会把同一
语速档的正样本一起压掉，所以从 v2 起不再拿它们训练（代价是这类短语有约 78% 会触发）。v3 用 webdemo 收的 31 条真人录音
（两位说话人）进训练，是目前最有效的一步：没有真人录音的各种配方在这 31 条上只有 58%～71%，加进去之后按说话人分层的
四折交叉验证折外召回 100%，之前所有版本都给 0 分的几条（快说、轻声）全部上来了。它只证明了对这两位说话人泛化得好，
没录过的人靠合成语音兜底；**再录几个人、几种距离和语气**放进 `training/wakeword/real/siu_maau_jan/positive/<说话人>/`
重训，收益仍然最大；`catman-io run` 里每次唤醒前后那一段音频也会存进日志目录，误唤醒的可以直接当反例。

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[train]"
python -m training.wakeword all --config training/wakeword/configs/siu_maau_jan.yaml
python -m training.wakeword install --config training/wakeword/configs/siu_maau_jan.yaml   # 复制到包里本机试用
python scripts/wakeword_model.py publish v3 --notes "改了什么、真机表现" --push            # 发布成版本分支
```

### 网页版测试（浏览器麦克风）

```bash
catman-io webdemo --open                   # 默认 http://127.0.0.1:8765 ，--record-dir 指定录音目录
catman-io webdemo -c config.yaml --open    # 对话 demo 页要按配置组装整条管线，带上 config
```

两个页面：

- `/`（唤醒词测试）：点"开始监听"，对着麦克风说「小貓人」，能看到实时分数、命中记录、折合每小时的命中次数；
  "保存最近 3 秒"会把录音存成 16 kHz WAV，正好用来收集真人正样本和误唤醒片段，存下来的样本可以回放、删除。
- `/dialog`（对话 demo）：浏览器麦克风与扬声器接上整条管线——说「小貓人」→ 听到"叮"→ 说话 → 识别 → 应答 → 合成的回复
  在浏览器里播出来；页面上能看到状态在 待唤醒 → 聆听中 → 思考中 → 播报中 → 跟进 之间流转，每回合的识别文本、
  命中的意图、回复和各段延迟（唤醒后多久开口、说完到出声、全程）。"按钮唤醒"不用喊唤醒词，播报中按下就是打断。
  和设备上 `catman-io run` 共用同一套部件。Live 可直接闲聊，本地识别需先 `catman-io setup --asr`，
  再按需配置 `brain.llm`。两个模式的 Edge TTS 都要联网。

浏览器只允许 `http://localhost` 或 https 页面用麦克风，在别的机器上开页面要走 SSH 隧道
（`ssh -L 8765:127.0.0.1:8765 <主机>`）。

## 配置

见 [config.example.yaml](config.example.yaml)，每个键都有注释。密钥一律不写进 YAML，用 `*_env` 指向环境变量。
要点：`audio.device` / `output_device`（设备编号或名字子串，`catman-io devices` 查）、`actions.weather` 的经纬度、
`intent.llm` 与 `brain.llm`（OpenAI 兼容端点，Gemini 的兼容端点也行）、`brain.catman`（delegate 用）、
`api.host`（给 Docker 里的 catman 访问要改成 `0.0.0.0`）。

## 开发

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,train,audio,asr,tts,demo,live]"
catman-io setup
python scripts/wakeword_model.py pull                    # 没有模型时相关测试会跳过
ruff check catman_io training tests && pytest -q
CATMAN_IO_NETWORK_TESTS=1 pytest -q -m network            # 要联网的（edge-tts）
CATMAN_IO_TEST_ASR_ROOT=data/models/asr pytest -q tests/test_asr.py   # 有识别模型时
```

## 路线图

1. ✅ 唤醒词（粤语）、端点检测、粤语识别、三层意图、动作、对话模型、粤语合成、整条流水线
2. ✅ 回合日志与 bad case 飞轮、给 catman 的 HTTP API 与技能
3. 用真人录音重训唤醒词；在目标设备上校准阈值与端点参数
4. catman 侧 voice 渠道，让 delegate 的结果直接从扬声器出来（协议草案见 integrations/catman/README.md）
5. ✅ 网页 demo 的完整对话管线、Gemini Live 推流和粤语教学
6. 离线粤语 TTS、智能家居预置意图
