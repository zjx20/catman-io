# 在 VPS 运行 SenseVoice

Catman 设备负责唤醒、VAD、规则、动作和播音。ASR 收一条发言的 PCM，返回转写、语种和模型耗时。
设备不需要安装 sherpa-onnx。VPS 不需要麦克风、GPU、PyTorch 或 Gemini 密钥。服务不保存录音和转写。

**升级时先更新 ASR 服务，再更新设备。** 先在所有实例重新构建镜像，用下文的 `reset` 消息确认能收到
`ready`，再发布跨句复用连接的客户端。新服务同时接受只说一句就关闭连接的旧客户端。
`/healthz` 只报告模型就绪，无法判断服务是否支持重置。

## 1. 在 VPS 上启动

使用带 Compose v2 和 BuildKit 的 Docker。保留仓库或部署包的目录结构，构建时会用到
`catman_io/asr/`、`catman_io/voiceprint/` 和 `catman_io/audio/` 里的文件。以下命令从解压后的根目录或仓库根目录执行。

```sh
./deploy/sensevoice/up
curl -fsS http://127.0.0.1:8767/healthz
```

启动脚本首次在 `deploy/sensevoice/.env` 生成随机令牌，文件权限为 600，重启沿用。也可事先设置
`CATMAN_IO_ASR_TOKEN`。不要上传、提交或分享 `.env`。首次构建要能访问 Docker Hub、PyPI 和
[模型发布包](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2)。
镜像内含原版 SenseVoice Small INT8，启用自动语种和 ITN。构建时校验压缩包，启动时校验权重和词表。
模型预热完成后，健康检查返回 `{"status":"ok","model":"sense-voice-2024-07"}`。

同一镜像还包含 [CAM++ 中英增强版](https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx)。
独立部署默认只运行 ASR。需要声纹时，在 `deploy/sensevoice/.env` 加入
`SPEAKER_MODEL=/model/campplus.onnx` 后重新执行 `./deploy/sensevoice/up`。
也可以向 Python 服务传 `--speaker-model`。加载成功时同端口增加 WebSocket `/v1/speaker`，
健康检查多一个 `"speaker":"campplus-zh-en-advanced-v1"` 字段。权重校验或加载失败时只关闭此能力。
声纹独占一个推理线程，单独计算连接名额，沿用本服务的 Bearer。详见[协议和网关配置](../voice/README.md#声纹协议)。

升级后、设备接入前，可从项目根目录执行以下检查。它在容器内用同一条连接发送两段 80 ms 静音，
核对每次的采样数和 `ready`，令牌只从容器环境读取。看到 `reset/ready OK` 即可更新设备。

```sh
docker compose -f deploy/sensevoice/compose.yaml exec -T sensevoice python - <<'PY'
import asyncio
import aiohttp
from catman_io.asr.protocol import MIN_SAMPLES, MODEL, read_token

async def check():
    async with aiohttp.ClientSession(headers={"Authorization": "Bearer " + read_token()}) as session:
        async with session.ws_connect("http://127.0.0.1:8767/v1/asr") as ws:
            for _ in range(2):
                await ws.send_bytes(bytes(MIN_SAMPLES * 2))
                await ws.send_json({"op": "recognize", "samples": MIN_SAMPLES})
                result = await ws.receive_json()
                assert result["op"] == "result" and result["samples"] == MIN_SAMPLES
                assert result["model"] == MODEL
                await ws.send_json({"op": "reset"})
                assert await ws.receive_json() == {"op": "ready"}
    print("reset/ready OK")

asyncio.run(asyncio.wait_for(check(), 10))
PY
```

默认只有一份模型，串行推理，最多 4 个连接或请求名额，容器内存上限 1536 MiB。
首次启动后可在 `deploy/sensevoice/.env` 里修改以下可选项，保留原来的令牌行。
调整后从项目根目录重新运行 `./deploy/sensevoice/up`。

| 变量 | 默认 | 作用 |
|---|---:|---|
| `ASR_THREADS` | `auto` | 单次推理的线程数，自动使用全部可用逻辑 CPU，或填正整数 |
| `ASR_CPU_LIMIT` | 0 | Docker 容器整体的 CPU 配额，0 表示不额外限制，可填 2 或 1.5 等 |
| `ASR_MAX_CLIENTS` | 4 | 每条 WebSocket（包括空闲连接）和每个进行中的 HTTP 识别都占一个名额，满了返回 503 |
| `ASR_PORT` | 8767 | VPS 回环监听端口，修改后同步调整隧道或反代 |

`auto` 在服务启动时读取进程 CPU 亲和性和 cgroup v1/v2 配额，取较小值。小数配额向上取整，
至少用一个线程。例如 8 核 VPS 默认用 8 个线程，如果只给容器 2 个 CPU，就自动用 2 个线程。
固定 `ASR_THREADS=2` 只调整推理线程池。要限制整个容器的 CPU 用量，可以保留自动模式并设置配额。

```dotenv
ASR_THREADS=auto
ASR_CPU_LIMIT=2
```

也可以临时用 `ASR_THREADS=2 ./deploy/sensevoice/up` 启动。直接运行 Python 服务时，
`--threads auto` 或 `--threads 2` 优先于环境变量 `ASR_THREADS`。
用 `docker compose -f deploy/sensevoice/compose.yaml logs sensevoice` 查看启动日志中的
`SenseVoice inference threads=2 (requested=auto)`。线程数与允许的客户端数分别控制。

```sh
cd deploy/sensevoice
docker compose ps
docker compose logs --tail 50
docker compose down
```

最后一行用于停服。镜像和令牌保留。要更换令牌，在两端同步更新后重启服务与 Catman。

## 2. 在 Catman 设备上连通服务

下文介绍独立部署和原有的 ASR 发现接口。与 TTS 一起使用时也可采用 [Voice 统一发现](../voice/README.md#统一发现)，在设备上设置 `voice.discovery_url` 和 `voice.token_env`。两种发现模式只能选一种。统一发现模式仅使用显式配置的 `asr.remote.fallback_url` 做 HTTP 兜底。

**方案 A，SSH 隧道。** 适合先试用，无需向外开放 8767。假设 VPS 上解压到了
`~/catman-sensevoice`，设备上的项目数据放在 `/mnt/usb/catman-io`。按实际路径调整。
用 SSH 读取自动生成的那一行密钥，客户端的令牌文件只含值。

```sh
VPS=user@your-vps
umask 077
mkdir -p /mnt/usb/catman-io
export CATMAN_IO_ASR_TOKEN_FILE=/mnt/usb/catman-io/asr.token
ssh "$VPS" 'sed -n "s/^CATMAN_IO_ASR_TOKEN=//p" ~/catman-sensevoice/deploy/sensevoice/.env' \
  > "$CATMAN_IO_ASR_TOKEN_FILE.new" &&
  test -s "$CATMAN_IO_ASR_TOKEN_FILE.new" &&
  mv "$CATMAN_IO_ASR_TOKEN_FILE.new" "$CATMAN_IO_ASR_TOKEN_FILE"
ssh -NT -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -L 127.0.0.1:8767:127.0.0.1:8767 "$VPS"
```

保持隧道运行，在另一终端执行下一节。隧道监听地址需要在 Catman 进程所在的网络空间可达。
若 Catman 运行在独立容器内，容器的 `127.0.0.1` 指向容器自身。可在同一网络空间运行隧道或选用 HTTPS。

**方案 B，HTTPS 反代。** 适合长期使用。保留容器的回环端口，给已有的反向代理配置有效证书。
例如在 VPS 的 Caddy 配置中加入以下站点，替换域名。仍需把同一份令牌安全地交给 Catman。

```caddyfile
asr.example.com {
    reverse_proxy 127.0.0.1:8767
}
```

将客户端的 `asr.remote.url` 改为 `https://asr.example.com/v1/asr`。代理需支持 WebSocket Upgrade、
透传 Authorization、允许至少 2,080,000 字节请求体。允许 WebSocket 长连接，代理空闲超时应明显长于
25 秒心跳间隔，建议至少 75 秒。避免记录请求头和正文。
客户端直连配置的地址，不使用系统 HTTP 代理或跟随重定向。明文 HTTP 只允许回环地址。

### 地址发现

如果服务实例常重建，使用部署方提供的固定入口。发现接口由外部网关提供，SenseVoice 容器仍只监听
`/healthz` 和 `/v1/asr`。可按下例修改设备的 `config.remote.yaml`，将域名替换为实际的固定域名。

```yaml
asr:
  backend: remote
  remote:
    discovery_url: https://gateway.example.com/asr/endpoint
    fallback_url: https://gateway.example.com/asr/v1/asr
    fallback_to_live: true
    timeout: 4.0
live:
  enabled: false
```

设备启动时发送 `GET /asr/endpoint`，使用与识别接口相同的 `Authorization: Bearer <token>`。
网关成功时返回 HTTP 200、`Cache-Control: no-store` 和以下格式的 JSON。

```json
{"status":"ok","model":"sense-voice-2024-07","url":"https://instance.example.com/v1/asr"}
```

客户端校验状态、模型和完整 URL。发现、直连、固定兜底都要求 HTTPS，禁止用户名密码、查询串、片段、
重定向和系统代理。只有本机回环测试可用 HTTP。HTTPS 发现接口不能把直连地址降级为 HTTP。
网关会决定哪个实例能收到设备的令牌和音频，请只使用受信的固定域名。

- 配置了 `discovery_url` 就忽略静态 `url`。客户端按返回的完整地址建立 WebSocket，正常连接期间不重复发现。
  不配置发现接口时，仍可按方案 A 或 B 使用静态 `url`，同样跨句复用连接。
- 断开后后台重新发现并连接。重试间隔从 0.25～0.5 秒开始，指数增长并加入随机抖动，最长 30 秒。
  无需说话来触发恢复。若新旧实例切换期间直连握手返回 404 或 410，设备会重新发现，不重放当前句。
  握手鉴权失败或发现响应非法时停止重试，请修正后重启客户端。
- 固定兜底只在直连不可用时按整句 POST 一次，下一句优先用已恢复的直连。配置中显式写出
  `fallback_url` 时，固定入口先于 Live。空串 `""` 关闭 HTTP 补发。省略该项或填 `null` 时，
  开启 `fallback_to_live` 的对话直接切换 Live。其余发现模式默认从 `/asr/endpoint` 推导同一网关的 `/asr/v1/asr`。
  静态模式沿用旧行为，只有连接中断才向原地址补发一次。超时后不会额外再等一个完整的 ASR 等待周期。
- 上线前可用 `catman-io asr -c config.remote.yaml 录音.wav` 验证发现、令牌与 HTTP 转写。
  这是单独的 HTTP 诊断，按需发现，不额外占用 WebSocket 名额。

## 3. 在 Catman 设备上试音

使用带有 `remote` 后端的 catman-io 代码，在项目根目录执行。下面的命令使用方案 A。
可将[配置示例](../../config.remote.yaml)中的 `asr`、`vad` 和 `live` 节合并到现有配置，保留原设备的
`data_dir`、音频设备、规则和 TTS 设置。示例已开启故障切换，已有部署需补装 `remote` 和 `live` 扩展。
如果希望原声只发给 VPS，保持 `live.enabled`、`asr.remote.live_on_miss` 和 `asr.remote.fallback_to_live`
都为 `false`，可省去 Live 扩展和 Gemini 密钥。

```sh
export CATMAN_IO_ASR_TOKEN_FILE=/mnt/usb/catman-io/asr.token
export GEMINI_API_KEY_FILE=/mnt/usb/catman-io/gemini-aistudio-apikey.txt
curl -fsS http://127.0.0.1:8767/healthz
pip install -e ".[remote,live,audio,tts,demo]"
catman-io asr -c config.remote.yaml tests/data/negative_weather_wanlung.wav
catman-io setup
python scripts/wakeword_model.py pull
catman-io run -c config.remote.yaml
```

第一条试音走 HTTP，打印转写、语种、模型推理耗时和 RTF。整条对话用 WebSocket。
也可以 `catman-io webdemo -c config.remote.yaml` 后打开 `/dialog`，或用 `catman-io listen`
保存切好的 WAV。`listen` 在等待远端结果时继续采集，按录音文件名依次显示转写或错误。
只有设备上需要唤醒模型。已经装好唤醒模型时可跳过 `setup` 和 `pull`。
样例关闭回合录音保存，仍会在设备的 `data_dir` 写文本日志。`listen` 会另存 WAV。
若使用 USB 数据盘，请把 `data_dir` 和 `listen --out-dir` 指向盘内目录。Edge TTS 仍会联网合成。

- `asr.backend: remote` 开启远程识别。令牌优先读 `asr.remote.token_env` 指定的环境变量，
  默认 `CATMAN_IO_ASR_TOKEN`，其次读对应的 `*_FILE`。取值为 16 到 256 个无空格的可打印 ASCII 字符。
- 远端固定使用 `sense-voice-2024-07`。本地 `asr.model`、`language`、`threads`、`use_itn` 对它无效。
  `asr.remote.require_cantonese` 默认开启。普通话或语种不确定的新指令会被请用粤语重说。
  只有紧接本机追问的免唤醒普通话回答可以补所问的单个结构化参数，例如「五分钟」。
  语言标签可能误判，`asr` 和 `listen` 仍会显示各语种的原始识别结果。
- `asr.remote.live_on_miss: true` 启用[混合对话](../../docs/live.md#混合对话)。
  新指令仅在识别为粤语且本机规则命中时走本机动作，其他非空语音交给 Live 重听原声。
  此时 `require_cantonese: false` 也不会放开本机语种限制。想允许多语种发起动作可用 `live.mode: assistant`。
- 想临时绕过 VPS，可用 `catman-io run -c config.remote.yaml --live-only`，网页对话把 `run` 换成 `webdemo`。
  `--live-only` 与 `--live` 等效，只需要 Gemini 密钥。去掉参数后按原配置启动。
  要长期跳过 ASR，设置 `live.enabled: true`。`--no-asr` 会连同 Live 一起关闭。

### 故障切换

在 Catman 端设置 `asr.backend: remote`、`asr.remote.fallback_to_live: true` 并保持 `live.enabled: false`。
老配置省略切换开关时默认关闭。`run` 和 `webdemo` 的对话页支持自动切换，`asr`、`listen` 只测试识别器。
Gemini 密钥只放在 Catman 端。首次切换时读取 `GEMINI_API_KEY`，其次读 `GEMINI_API_KEY_FILE` 指向的
原始密钥文件，默认也可用当前目录的 `gemini-aistudio-apikey.txt`。需要代理时给 Catman 配置 `HTTPS_PROXY`。

- 在仅启用故障切换的配置下，正常时只向 VPS 推送原声。连接失败、超时、断线、HTTP 408 / 429 / 5xx、服务繁忙或推理失败时，
  本机等 VAD 确认断句。若未显式指定固定兜底或兜底也暂时不可用，把这句话的完整音频分帧交给 Google。
  不发送唤醒前的音频。发现、直连或兜底鉴权失败或协议不合法时，直接报错，不触发 Live。
  示例在断句后最多再等 VPS 4 秒，提前收到错误就立即切换。长句推理较慢时可调大 `asr.remote.timeout`。
- 空转写、鉴权失败、数据不合协议或取消都不会触发切换。非粤语或规则未命中只在开启 `live_on_miss` 后触发接管。
  Live 使用 `live.mode` 的指令策略，示例的 `immersion` 仍要求用粤语发起动作。只执行一次，已执行的动作不会重放。
- 切换后，免唤醒窗口内的跟进直接流给同一 Live 会话，保留追问。窗口结束、重新唤醒或闹铃会结束备用会话，
  下次唤醒先试 VPS。这里不套用直接使用 Live 时的待机保活。启用 `live.memory.enabled` 时会按 Live 设置带入文字记忆。
- 如果 Gemini 也无法响应或密钥不可用，设备直接播出随包粤语提示「而家連唔到語音助手，等陣再試吖。」
  这句无需 Edge TTS 或网络。`--no-tts` 或 `tts.backend: none` 仍禁用语音。已完成的动作优先播真实结果。
- 仅开启故障切换时，回合日志的 `live_fallback` 为 `asr_unavailable` 或 `followup`。前者还记录 `remote_asr.error`
  和断句后的 `remote_asr.wait_ms`。切换成功记为正常回合，`asr_backend` 为实际的 Live 模型名。

## 4. 提前识别和耗时

设备在 `run`、`listen` 和网页对话流水线启动时异步建立连接。空闲只收发心跳。确认有效发言后，
增量上传起声前预留和已确认的音频，排除待机、唤醒上下文和未达最短发言的噪声。
默认每帧 80 ms，`early_ms: 200` 在第 3 帧静音时满足，`trailing_silence_ms: 600` 在第 8 帧结束。
两次判断之间约有 400 ms 可用于传输和推理。试算还要等保留的尾帧齐全，调大 `tail_pad_ms` 会推迟试算。
`early_ms: 0` 关闭试算，仍然边说边上传。

- 每次停顿最多试算一次，全句最多两次。用户继续说话，旧结果作废，句中停顿保留。用完次数仍可在收口时识别整句。
- 收口比对音频前缀和采样数。完全相同时直接使用已返回的结果，正在推理则等待同一个请求。
  用户改口或达到时长上限时补齐最后的音频。只有最终文本会进入规则、回复、字幕和日志。
- 正常结果立即交给本机处理，后台完成 `reset` / `ready`。收到空转写后重听也从零开始。
  重置失败会丢弃该连接，已经交付的结果保持有效。取消未结束的发言会断开并新建连接，不重放旧句。
  模型若已开始一次计算，服务端可能算完再丢弃。`asr.remote.timeout` 默认 8 秒，示例为 4 秒，
  控制发现和握手、单次响应和断句后的等待上限。
- `catman-io journal show <回合ID>` 中的 `lat_asr_ms` 是断句到收到最终文本的耗时。
  `remote_asr` 记录模型、试算次数 `previews`、是否复用 `reused`、收口时是否就绪 `ready_at_endpoint`、
  是否尝试 HTTP 补发 `fallback`、最终那次服务端推理耗时 `inference_ms`。测真实延迟时使用麦克风或
  `run --wav ... --realtime`，注意 WAV 模式的音频时钟以 80 ms 为单位。

## 5. v1 接口

| 方法与路径 | 输入 | 输出 |
|---|---|---|
| `GET /healthz` | 无需认证 | 预热成功后返回状态和模型名 |
| `POST /v1/asr` | `application/octet-stream`，整句原始 PCM | 一条识别结果 |
| `GET /v1/asr` + WebSocket Upgrade | 二进制音频帧和文本控制帧 | 每个识别请求对应一条结果 |

两种识别请求都带 `Authorization: Bearer <token>`。音频统一为 **16 kHz 单声道有符号 16 位小端 PCM**，
不要带 WAV 头或 Base64。最短 80 ms，最长 65 秒，给 60 秒发言留出起声前预留和尾音空间。
响应中的 `samples` 是每声道采样点数，等于 PCM 字节数除以二。语言为 `yue`、`zh`、`en`、`ja`、`ko` 或
`unknown`。全零 PCM 或只有标点的转写会返回空文本和 `unknown`，设备按没听清处理。

每条 WebSocket 可串行处理多句话。握手成功后即可发第一句，服务端不会主动发送开场消息。
客户端连续发送偶数字节的二进制消息，单条不超过 64 KiB。
服务端缓存这句话的 PCM。需要一次整句推理时，发送小于 256 字符的 JSON 文本消息。

```json
{"op":"recognize","samples":25600}
```

`samples` 必须是整数，与本句累积采样数完全相等，并且大于本句上次请求的值。每句最多请求三次。
服务端依次处理同一连接的所有消息。客户端按需继续追加音频。HTTP 和 WebSocket 返回相同格式。

```json
{"op":"result","model":"sense-voice-2024-07","samples":25600,"language":"yue","text":"而家几点。","inference_ms":62.9}
```

**句间重置**。确认采用最后一次结果后，客户端发送 `{"op":"reset"}`。服务端清空本句的 PCM、
采样数和已用识别次数，回复 `{"op":"ready"}`。收到 `ready` 才能发送下一句。采用提前识别结果时也要重置，
无需为同一段音频再请求一次识别。不能在等待结果期间用 `reset` 中断推理，取消时直接关连接。
旧客户端可以在收到结果后直接关闭 WebSocket。

HTTP 常见错误为 400 音频格式错误、401 鉴权失败、408 上传超时、413 音频过长、
415 请求类型错误、500 推理失败和 503 连接已满或传输中断。WebSocket 控制或音频错误返回
`{"error":"invalid_request"}` 等错误后断开，协议层错误可直接关闭连接。
HTTP 整句上传限时 15 秒。WebSocket 没有业务空闲超时和总寿命上限。空闲约 25 秒时服务端发送
WebSocket Ping，客户端应回复 Pong。心跳不进入音频或 JSON 协议。丢失心跳会释放连接名额，
服务正常停机时发送关闭码 1001，设备可重新发现实例。

## 排查

- 健康检查成功但试音失败，先核对两端令牌。若返回 401，检查是否有旧的 `CATMAN_IO_ASR_TOKEN` 覆盖了文件。
- HTTP 试音正常、对话连接失败，检查反代是否放行 Upgrade 和 Authorization，是否发生路径跳转。
- 录音能转写但没有动作，检查 `asr_lang`、`require_cantonese` 和本地规则。用
  `catman-io intent parse "而家幾點"` 检查规则。
- 若怀疑停顿过早，先对照 `early_ms: 0` 和默认值的 `remote_asr`、`lat_asr_ms`。
  用户还没说完就断句时应增大 `vad.trailing_silence_ms`。
