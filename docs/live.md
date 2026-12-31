# Gemini Live 粤语助手

## 说一次试试

按 [快速开始](../README.md#gemini-live-和浏览器麦克风) 安装后运行 `catman-io webdemo -c config.live.yaml`，
在 [对话页](http://127.0.0.1:8765/dialog) 点「开始」。浏览器需要麦克风权限。使用扬声器时保持回声消除开启。
Live 首次连接默认关闭浏览器额外降噪和自动增益，减少吃掉句首的情况。手动选过的设置优先，
调整后点「停止」再点「开始」生效。
已配置 USB 试用环境的机器也可[用 SSH 启动](../deploy/live/README.md)。

| 试法 | 预期行为 |
|---|---|
| 用普通话说「现在几点了」 | 教「而家幾點呀」，不调用报时工具 |
| 在跟进窗口内用粤语问「而家幾點呀」 | 读取主机的当前时间，用粤语回答 |
| 普通话「帮我计时十分钟」，然后粤语「唔該幫我計五分鐘呀」 | 先示范十分钟的说法，只设置一个五分钟的计时器 |
| 「幫我計時」，听到追问后说「三分鐘」 | 只在听到时长后设置计时器 |
| 「幫我計五分鐘呢句廣東話講得啱唔啱呀」，然后跟读 | 把纠音和紧接的一次跟读当作练习 |
| 「唔該話我知而家幾點同埋今日幾號呀」 | 依次查时间和日期，再合并回答 |
| 「我屋企隻貓叫芒果呀，幫我記住。」说完等答复结束，停止对话再开始，问「你記唔記得我隻貓叫咩名呀？」 | 第一次页面显示「更新记忆」成功。新会话可以直接用粤语答「芒果」 |
| 在回答中直接说话或再叫「小貓人」 | 终止旧回合的合成与排队播放，接收新指令 |

可查看网页上的工具记录、拦截标记和回复。**以工具实际返回为准**。Live 对短句、相同书面用词、
混合语言和有口音的跟读仍可能判断错误，可能出现该执行却只教学，或把普通话听成粤语。
例如「幫我計五分鐘」曾被听成普通话的「帮我改五分钟」，加上「唔該」和句末「呀」更容易区分。
保持转写自动检测语言，避免给粤语加权后将普通话也当作粤语。
语种标签来自模型的工具参数，纯转写回答可能没有语种。先用计时、报时等低风险动作试用。
设备操作应由目标服务另外核对权限和必要的确认。打断无法撤销已发出的外部请求。

## 三种模式

在 [config.live.yaml](../config.live.yaml) 调整 `live.mode`。

| 值 | 允许的工具 |
|---|---|
| `immersion`（默认） | 新指令须经模型确认为粤语，其他语言先教粤语说法。本机追问缺少的参数时，下一句可以用普通话补答 |
| `tutor` | 回答、纠音和跟读，开启文字记忆时可以查旧课、更新记忆，不注册设备或计时工具 |
| `assistant` | 接受多语种的明确指令，仍用粤语回答 |

例如用粤语说「唔該你幫我計時呀」，本机追问「要計幾耐呀？」。这时用普通话答「三分钟」就能开始计时。
如果改用普通话说完整的「帮我计时三分钟」，仍会进入教学。调音量时也可以只答「三十」或「百分之三十」。

补答只限同一连接、免唤醒窗口内紧接着的一句。模型仍要按实际语种调用原工具并标明是操作请求。
本机会核对整句只含所问的一个参数，且与工具参数一致。数值冲突时重新问，已有参数不能被改写。
自由文本、练习、复合请求、被打断的追问和从历史导入的对话都不适用。模型只口头追问、
没有用粤语指令调用工具时，也不会放宽语种检查。

优先用 `config.live.yaml`，它开启文字记忆，关闭回合录音、调试日志和管理 API。
也可以给现有的 `run` 或 `webdemo` 加 `--live-only`（与 `--live` 等效），此时日志、动作及其他设置沿用原配置。
即使配置了远程识别，程序也会跳过 ASR，直接将唤醒后的原声交给 Gemini Live，无需 VPS 令牌。
`--no-tts` 只看文字，`--no-asr` 会同时关闭 Live 和所有 ASR。`listen` 和 `asr` 只用选定的识别器。
若希望优先使用 VPS 上的 SenseVoice，只在故障时把本句和免唤醒跟进交给 Live，
请用[远程配置与故障切换](../deploy/sensevoice/README.md#故障切换)。这种模式等断句并确认故障才连接 Gemini。

## 混合对话

在 `run` 或 `webdemo` 使用 [config.hybrid.yaml](../config.hybrid.yaml)，先按
[远程部署说明](../deploy/sensevoice/README.md)配置地址和令牌。现有的远程配置也可以只加
`asr.remote.live_on_miss: true`，保持 `live.enabled: false`。这个开关与故障切换独立，默认关闭。

1. 设备在唤醒后把语音流给 SenseVoice，等 VAD 断句才采纳最终结果。只有判为粤语的新指令才走本机规则。
   紧接本机追问时仍允许用普通话补单个结构化参数。命中后在本机处理，执行失败也不会把同一动作转给 Live 重试。
2. 拿到非空转写后，如果语种未判为粤语，或粤语规则未命中，设备就建立 Live 对话。
   上传的是从端点缓冲取出的整句 PCM 原声，包含保留的首尾帧。设备不会把 SenseVoice 转写或唤醒录音
   交给 Gemini，也不经过两个文本 LLM。
   `immersion` 模式让 Gemini 重新听发音，普通话新指令先示范，`assistant` 允许多语种操作。
   `tutor` 下所有非空语句都交给 Live 陪练，禁用规则动作。
3. Live 接管后，免唤醒跟进和人声打断直接流给同一会话。设备继续做唤醒和 VAD，ASR 长连接仅保活。
   开口确认后开始发音频，断句时只补齐尾帧。混合示例中普通跟进窗口为 6 秒，追问为 12 秒。
   重新唤醒、窗口结束、停止或闹铃会关闭接管会话。下一次唤醒重新尝试 SenseVoice。
4. 仅当另一个开关 `asr.remote.fallback_to_live` 打开时，远程识别暂时不可用也能发原声给 Live。
   空转写按本机重听策略处理，鉴权和协议错误直接报错。两种开关都不会重放已经执行的动作。

示例只记录 Live 回合，文字记忆在独立的 `data/hybrid` 目录。设 `live.memory.enabled: false` 可停用。
网页对话页显示本轮的接管原因。启用回合日志时，`live_fallback` 会记下 `non_cantonese`、`rule_miss`、
`tutor`、`asr_unavailable`、`followup` 或 `barge_in`。接管后，字幕与聊天记录使用 Live 的输入转写。

## 音频和工具

1. 待机只在运行 catman-io 的主机做唤醒检测。网页会持续把麦克风音频送给这台主机。
   直接使用 Live 时，叫「小貓人」会预先建立 [Gemini Live WebSocket](https://aistudio.google.com/docs/live-api/get-started-websocket)。
   本地 Silero 确认用户开口后，从唤醒后的起声缓冲开始，边说边发 16 kHz 单声道 int16 PCM。
   每帧 80 ms，配置中的 560 ms 尾静音用于判断用户说完。若经常说到一半停顿或慢速跟读，
   可将 `vad.trailing_silence_ms` 增加到 960，代价是每句多等约 400 ms。
   单次发言默认最长 60 秒，达到上限时强制切句，可通过 `vad.max_utterance_ms` 调整。
2. 默认使用 [Gemini 4 Live](https://aistudio.google.com/docs/models/gemini-4-live)（`gemini-4-live`）的
   `BidiGenerateContent` 协议和默认快速模式。关闭服务端自动 VAD，由本机发开始与结束消息。
   可手动把 `live.model` 改为 `gemini-live-1`，客户端会改用
   [Live Interactions](https://aistudio.google.com/docs/live-api/live-interactions)。全双工版本有不同的
   [音频连续发送和打断要求](https://aistudio.google.com/docs/live-api/duplex)，当前客户端只实现手动回合协议。
   用户说话、按唤醒按钮或点「停止播报」都可以中断。外放会误触发插话时，可把 `live.barge_in` 设为
   `false`，继续用唤醒词或按钮打断。
3. 工具由内置和现场 YAML 意图生成，复用本机动作、计时器和缺槽追问。现场规则更新后下轮重新声明工具。
   配了 `brain.catman` 才提供委派工具。仅转写文本不能直接触发动作。动作调用需通过语言、练习语境、
   参数、限次和回合有效性检查。缺少用户原话、被最长时长截断、语种不明时不执行。
   Gemini 4 Live 已发起声事件时，若工具比转写或句末事件先到，最多等 350 毫秒，
   等不齐就拦截动作，避免把练习句的前半段当成指令。
4. 普通动作优先直接播放本机给出的结果。缺参数时会追问，补全后才执行。工具发起的追问会显示「待补充」。
   导入历史后，计时和音量设置会复核本轮粤语或普通话转写里的数值，避免沿用历史记录的参数。
   听到明确的计时请求且模型已在问时长时，可复用缓存的「要計幾耐呀？」。仅本次对话可接着回答时长。
   复合任务可继续调用工具并汇总，断线时尽量先播报已确认的结果。每轮最多
   `live.max_tool_calls` 次。等待正式回答出声超过 `live.progress_after` 秒会提示一次，设成 0 可关闭。
   实测 Gemini 4 Live 的 WebSocket 拒绝单独请求 `TEXT` 输出。程序请求音频和双向转写，
   提示词要求用 `speak` 工具交付教学、闲聊和追问的粤语文字。协议允许模型直接生成语音。
   设备丢弃模型音频，用本机动作回复、`speak` 工具文字或已收到的模型语音转写做合成。
   未定稿的用户转写只显示在字幕中。
5. 默认的 Edge TTS 使用 `zh-HK-HiuMaanNeural`。固定短语后台预热，随机回复只查缓存。
   开始收到可解码的 MP3 后先播前半段，后续只追加未播放的采样点。
   流式合成首次请求超过 `tts.timeout` 的一半还没有收到音频时，会在原有总时限内重试。
   已交给播放器的语音不会从头重播。网络持续超时仍可能导致本轮合成失败。
   Live 播放缩短每句首尾的静音，保留句中停顿。模型明确示范计时或报时，且原话符合相应规则时，
   优先播缓存的粤语例句。这项匹配只用于教学。示例配置开启了 `live.prewarm_clock`，
   每个有语音输入的分钟最多提前向 Edge 合成一次当前报时短句，只在内存保留最近一句。
   实际报时时如果跨了分钟，会按动作返回的新时间合成。设为 `false` 可取消这笔额外请求。
   Edge 合成文字会传到 Microsoft。也可选择[远程 TTS](../deploy/voice/README.md#统一发现)，
   将回复文本发送到自建服务。该路不预合成报时，只有显式开启 `tts.remote.fallback_to_edge`
   且出声前发生暂时故障时才会改用 Edge。网络质量、声卡缓冲和实际说话停顿都会影响体感速度。
6. 回答完有免唤醒窗口，普通动作约 6 秒，追问和多数对话约 12 秒。之后回到待机，停止发送音频。
   默认再保留连接和上下文 300 秒，期间重新唤醒可接着聊。多人共用时可设
   `live.idle_seconds: 0`，退回待机就结束云端会话。一个浏览器连接对应一条独立管线，
   关闭页面会释放这条管线和其中的计时器。为节省内存，`config.live.yaml` 的
   `live.web_max_clients: 1` 限制唤醒测试和对话页面合计只能同时启用一个麦克风。设为 0 可解除限制。
7. `live.max_turns: 0` 表示不按轮数换连接。正常聊天一直复用同一条 WebSocket。
   Gemini 4 Live 启用[服务端滑动窗口](https://aistudio.google.com/docs/live-api/session-management#context-window-compression)，
   上下文变长时可以移出最早的内容。服务端仍可能要求重连。旧配置里有 `max_turns: 8` 的可删掉这一行或改为 0。
   服务端要求换连接、规则热加载或短暂断网后，
   新连接会收到最近 **32 轮**已完成的对话（`live.history_turns`），包括双方各最多 300 字的转写或回复、
   动作状态和待补充的参数名。记录只在本机内存中暂存，不重发录音或重放动作。
   `live.history_chars` 默认 12,000，按包含说明和 JSON 的字符数计算，超出时优先保留最近的完整轮次。
   设 `live.history_turns: 0` 会关闭聊天历史的自动传递，仍可单独开启下文的记忆。待机超时或关闭页面会清空这份内存记录。

## 文字记忆

Live 已启用[用户语音转写](https://aistudio.google.com/docs/live-api/capabilities#audio-transcription)。
对话页会显示双方字幕。模型从原声判断语种和意图，转写可能有错字、简繁混用或漏字。
[Live 配置](../config.live.yaml)默认在 `data/live/` 使用两份文件。只传 `--live` 时，未显式配置记忆则关闭。
两份文件都不保存音频、等待提示或工具参数。文字内容以 UTF-8 明文保存，同一目录的使用者共享，不识别说话人。

| 内容 | 文件 | 默认保留方式 | 新会话如何使用 |
|---|---|---|---|
| 聊天历史 | `history.jsonl` | 含今天共 30 天，最多 1 MiB | 自动带入近 24 小时最多 3 轮完整聊天，其他内容按需查阅 |
| 短期记忆 | `memories.jsonl` | 更新后 24 小时到期，共 1,000 字 | 提供仍有效的话题、学习进度等 |
| 长期记忆 | `memories.jsonl` | 无固定期限，共 3,000 字 | 提供用户明确要求记住的偏好、称呼等 |

**新会话如何衔接**　建立连接时，程序把记忆和近期对话标明为以往的资料，只供参考，不代表当前要求或授权。
这些内容通过静默历史通道发给 Google，等用户开口才答。对话仍在同一个连接内时不会逐轮重发。
新会话只读聊天文件末尾的 64 KiB，按时间从旧到新提供完整问答，默认含说明及 JSON 最多 1,500 字。
跳过已标记为执行动作、追问动作参数及显式修改记忆的轮次。不会从磁盘恢复待补参数或重放动作。
同一会话因临时断线等原因换连接时，优先用内存里的对话，不重复导入磁盘聊天。记忆在建连时重新读取。
已经进入当前连接的内容可能继续留在模型上下文中，笔记到期或删除不会改写已经发出的内容。

**记忆怎么写**　用粤语说「我屋企隻貓叫芒果呀，幫我記住」，看页面是否显示「更新记忆 成功」。
模型通过 `memory_update` 新增或按 ID 更新一条笔记，用户明确要求保存、修正或删除时由本机按写入结果确认。
针对值得接着聊的话题，模型也可主动记下一条短期进度。自动保存由模型判断，不会在每轮结束后另调模型总结。
练习例句、引用或识别不清的指令不能作为修改长期记忆的依据。每条笔记最多 240 字，每类最多 32 条。
短期记忆按最后一次写入时间续期，写满先淘汰最旧的。长期记忆写满会提示整理，不会自动删除旧笔记。
笔记中的 `expires_at` 取主机本地时间，长期记忆为 `null`。

**聊天怎么查**　问到已有背景无法回答的旧事时，模型可用 `history_search` 查较早的聊天。
关键词模式可填 1 至 4 个词，优先命中较多词的记录，兼顾简繁体、全半角和大小写。
正则模式设置 `regex: true`，如 `[貓猫].{0,8}(叫|名)`，直接匹配双方各自的原文，不转换简繁。
正则限 128 字，使用 `live` 扩展里的 google-re2，不支持反向引用和环视。缺少依赖仍可用关键词。
可以按说话方 `user`、`assistant`、`both` 和最近几天筛选，最多返回 3 条，双方各最多 120 字。
命中片段会发给 Google，工具调用记录只显示名称和结果。读写记忆后同轮只可答复，不能继续操作设备。
普通话请求在沉浸模式下仍先教学，陪练模式可以查旧课。

**存储与清理**　聊天历史每行包含时间 `at`、用户转写 `user`（最多 512 字）和正式答复 `assistant`（最多 1,024 字）。
练习、教学、动作和记忆维护可带 `kind` 标记。只追加正常完成的语音问答，跳过中断、超时、截断、报错、
空转写、闹钟和历史检索的答复。首次追加或检索、跨天、写满时清理，写满后预留约四分之一空间。
笔记在读取和写入时清理过期项。停机期间没有后台任务。首次访问旧版 `memory.jsonl` 时，若新文件不存在，
会将其改名为 `history.jsonl`，两者并存时保留旧文件，只使用新文件。

```yaml
live:
  memory:
    enabled: true
    keep_days: 30
    max_bytes: 1048576
    recent_turns: 3
    recent_hours: 24
    recent_chars: 1500
    short_hours: 24
    short_chars: 1000
    long_chars: 3000
```

- 只想自动带入记忆，可设 `live.memory.recent_turns: 0`。仍可主动查询历史。
- 要停用两份文件和记忆工具，设 `live.memory.enabled: false` 并重启。旧数据保留，当前会话的重连设置独立生效。
- 「忘記我隻貓嘅名」只删除相应笔记，历史问答里仍可能查到。要彻底清空本地两份资料，应停止服务，
  删除 `history.jsonl`、`memories.jsonl` 和可能存在的旧版 `memory.jsonl`。`journal` 调试日志另行管理。
  请勿口述密码等敏感信息。

## 密钥、代理和限额

- 显式启用 Live 才读取密钥。依次查 `GEMINI_API_KEY`、`GEMINI_API_KEY_FILE` 指向的文件、
  当前目录的 `gemini-aistudio-apikey.txt`。文件只放原始密钥，建议限制为仅当前用户可读。
  若自定义了 `live.api_key_env`，只读取对应环境变量或同名加 `_FILE` 的变量。
- WebSocket 代理优先级为 `WSS_PROXY`、`HTTPS_PROXY`、`HTTP_PROXY`，遵守 `NO_PROXY`。
  典型用法是 `export HTTPS_PROXY=http://127.0.0.1:8001`。保持证书验证开启，
  需要自定义信任链时用 `SSL_CERT_FILE`。网页服务只建议绑定回环地址。
- Google 会收到本轮原声、系统指令、意图描述和例句、`intent.context` 以及需要回传的工具结果。
  服务端在会话期间会保留上下文。Gemini 4 Live 的 Bidi 协议不使用 Interactions 的存储参数。
  显式选择 Gemini Live 1 时会在创建 Interactions 会话时指定 `store: false`。
  请勿在规则描述、示例、工具播报文本或上下文中写入私密令牌。
- [Gemini 4 Live 免费档](https://aistudio.google.com/docs/rate-limits#gemini-4-live)当前未设每分钟和每天的
  请求次数上限，每分钟仍有 65,000 token 的限制。[Gemini Live 1](https://aistudio.google.com/docs/rate-limits#gemini-live-1)
  另有请求次数限制。配额按项目和模型设置，
  以[项目控制台](https://aistudio.google.com/rate-limit)和服务端实际响应为准。
  触发限额后当前管线按服务端给出的时间冷却，服务端没给时长时默认 60 秒。
  网络中断后，下一轮再建立连接。不会自动提交上轮语音或切换到其他模型。
- 每条连接建好后只推送新语音和本轮工具结果。Google 在服务端保留历史，
  [每轮的处理量](https://aistudio.google.com/docs/live-api/best-practices#pricing-billing)包含之前的上下文。
  [用量事件](https://aistudio.google.com/api-reference/live#LiveUsageMetadata)中的 `promptTokenCount` 已含缓存，
  也可能合并多次工具交互。逐轮相加无法还原控制台上的输入 TPM。重连时只在初始化阶段传一次文字记录。
  实测每轮把大段材料作为新的实时文字输入会触发限额，详见[串行多轮压测](live-stress.md)。
- 需要调试时可以只开 `journal.enabled`，让 `journal.save_audio` 保持关闭。日志会包含文字和槽位。
  `lat_live_ms` 是本地判定说完到首个工具请求或正式回复文字的时间，`lat_progress_ms` 是等待提示，
  `lat_first_audio_ms` 是正式回答开始交给输出设备的时间。它们都不含句末判定所用的静音和设备播放缓冲。
  `live_retry_seconds` 是限流后剩余的等待时间。

## 验证

```bash
pytest -q tests/test_gemini.py tests/test_live.py tests/test_live_memory.py tests/test_live_stress.py tests/test_pipeline.py tests/test_webdemo.py
CATMAN_IO_NETWORK_TESTS=1 pytest -q -m network tests/test_tts.py
# 下面这条会消耗 Live API 项目额度，请用包含唤醒词和指令的测试录音
catman-io run -c config.live.yaml --wav 指令.wav --realtime --out 回答.wav
```
