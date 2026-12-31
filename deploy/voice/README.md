# Catman Voice 合部署

在新 VPS 上用一份 Compose 启动两个容器。SenseVoice 和 Pokka 分开加载模型、接收请求、探活和重启。两个服务都只向宿主机回环地址发布端口。

| 容器 | 宿主端口 | 推理接口 | 健康检查 |
|---|---|---|---|
| `sensevoice` | `127.0.0.1:8767` | `POST /v1/asr`、WebSocket `/v1/asr` 和 `/v1/speaker` | `GET /healthz` |
| `pokka` | `127.0.0.1:8768` | WebSocket `/v1/tts` | `GET /healthz` |

**原有 ASR 已经在运行时**，直接使用 [Pokka 独立部署](../pokka/README.md)。这样无需迁移 ASR 的端口、令牌和 Compose 项目。两个独立项目与合部署项目默认会占用相同端口。

## 启动与验收

在仓库或部署包的根目录执行。需要 Docker Compose v2、BuildKit，以及构建时能访问 Docker Hub、GitHub、PyPI 和 Hugging Face。保持目录结构，组合文件通过 `extends` 引用两个独立服务的 Compose 文件。

```sh
./deploy/voice/up
cd deploy/voice
docker compose ps
curl -fsS http://127.0.0.1:8767/healthz
curl -fsS http://127.0.0.1:8768/healthz
docker compose exec -T pokka python probe.py '而家幾點呀？' '要計幾耐呀？' > demo.wav
```

新部署默认共用一个 `CATMAN_IO_VOICE_TOKEN`。首次启动没有任何令牌且当前目录没有 `.env` 时，脚本生成一个随机令牌，写入权限 600 的 `deploy/voice/.env`。外部提供的值不会写盘，后续启动要继续提供。令牌为 16 到 256 个不含空格的可见 ASCII 字符。检查配置时用 `docker compose config -q`，避免显示实际凭据。

已有 `.env` 保持原样。Compose 会优先采用各自的 `CATMAN_IO_ASR_TOKEN` 和 `CATMAN_IO_TTS_TOKEN`，缺失的一项才用共享令牌。若只从环境传入一个独立令牌且没有 `.env` 或共享令牌，脚本只生成另一个独立令牌。合部署不会读取其他目录的 `.env`。使用统一发现时，确认网关和两条直连都接受同一令牌，避免旧变量覆盖新配置。要保留两个不同令牌可用下文的静态地址方案。

在当前 `.env` 中保留令牌并按需调整线程。ASR 和 TTS 默认各用 2 线程，单容器内存上限均为 1536 MiB。
合部署还在 ASR 容器中加载一份 CAM++，独立用 1 个线程，只在设备主动发来唤醒片段时推理。
设 `SPEAKER_MODEL=` 可关闭它。设备端的声纹开关默认关闭。可在 8 vCPU 机器上试用下面的配置。

```dotenv
ASR_THREADS=4
TTS_THREADS=4
```

两个选项都支持 `auto`，各自单独检测当前容器的亲和性和 CPU 配额，无法感知另一个服务的线程预算。两核持续并发时，若两个逻辑 CPU 分属不同物理核，可以分别固定到不同 CPU 并设为各 1 线程。只设 `ASR_CPU_LIMIT` 和 `TTS_CPU_LIMIT` 仅限制 CPU 时间，不能保证两个进程运行在不同物理核。

## 浏览器试听

在开发机的仓库根目录运行，需要 `pip install -e ".[remote]"`。试听使用下文的统一发现入口和 Pokka 的 `ko-f` 音色。把发现地址和凭据分别放到 `CNB_VOICE_ENDPOINT` 和 `CNB_VOICE_TOKEN`，每行一个 `名称=值`。文件只放在本机，切勿提交。也可以在进程环境中设置这两个变量，省略 `--env-file`。

```sh
python -m scripts.voice_preview --env-file cnb-asr-service-endpoint-and-token.env
```

浏览器打开 [http://127.0.0.1:8770/](http://127.0.0.1:8770/)。在开发容器里运行时，把 8770 端口转发到本机。不要把试听端口公开。直接访问 `/v1/tts` 可能显示 `Upgrade Required`，这个路径只接受 WebSocket 握手。

选择例句或修改文字后点「合成并播放」。网页通过普通 HTTP 接收分块音频，由本机进程负责鉴权、发现与连接管理。勾选回听会把合成音频交给同一服务的 ASR，不录麦克风、不执行指令。用 Ctrl+C 退出。

试听页默认「首包即播」，还可选 50 ms 或 100 ms。设备的 `tts.remote.startup_buffer_ms` 默认保持 100 ms。在线首次合成时边收边播。合成完成后切换档位，网页会用同一段音频和各包的实际到达时间从头回放，保留起播等待和中途可能出现的空档。点「重新合成」才会为这句话发起新请求。

「首段可播放」从本机提交文字算到攒够所选时长的音频，不含浏览器输出延迟。页面按到包时间估算空档，实际听感可能不明显。下载的 WAV 只包含原始合成音频，不包含网络造成的等待和空档。

要带走样本，运行下面的命令。它会逐句合成 16 个例句并识别，完成后退出。生成的 HTML 内嵌原始 WAV、到包时间和回听文字，下载后双击即可离线对比三档缓冲，不含网关地址和凭据。

```sh
python -m scripts.voice_preview --env-file cnb-asr-service-endpoint-and-token.env \
  --export data/voice-preview/index.html
```

## 统一发现

动态实例由**外部网关**提供一个固定的 HTTPS 入口。Compose 只启动上面的两个推理进程。网关独立探活，
按就绪情况在一次响应里给出各项服务的完整 URL。域名、端口和路径可以不同。

```http
GET /voice/endpoint HTTP/1.1
Host: gateway.example.com
Authorization: Bearer <token>
```

成功时返回 HTTP 200、`Content-Type: application/json` 和 `Cache-Control: no-store`。响应示例如下。

```json
{
  "status": "ok",
  "services": {
    "asr": {"model": "sense-voice-2024-07", "url": "https://a.example.com/v1/asr"},
    "speaker": {"model": "campplus-zh-en-advanced-v1", "url": "https://a.example.com/v1/speaker"},
    "tts": {"model": "pokka-1.1-q8", "url": "https://b.example.com/v1/tts"}
  }
}
```

- 一项未就绪时省略对应的键。客户端只重试缺失的服务。未知服务会被忽略，可留给以后扩展。整体暂不可用时返回 503。401、403 或格式错误不会触发第三方兜底。
- 设备只为启用的远程能力建连。流水线启动后共享一次发现，每项独占一条 WebSocket，空闲约 25 秒发心跳。某路断开后退避重查，其余地址和模型标识没变就沿用，变更则等正在处理的句子结束再切换。正常跨句无需重新查询。
- 网关决定令牌和语音发往哪里，务必只公布自己信任的实例。发现、WebSocket 握手和 ASR 整句 HTTP 诊断共用一个 Bearer。客户端不跟随重定向，不走系统代理，禁止 URL 中的用户信息、查询串和片段。只在发现入口本身也是回环 HTTP 时允许返回回环 HTTP。
- `model` 是本次连接的模型标识，限 1 到 128 个 ASCII 字母、数字、点、下划线和短横线，首字符为字母或数字。ASR 的 `result` 和 TTS 的 `start` 必须与各自发现结果一致。更换模型时更新发现结果并让旧连接断开，设备就能重新发现。

设备端参考 [config.voice.yaml](../../config.voice.yaml)。下列配置可合并到现有配置，保留原有 Live 路由选项。配置统一发现后，两路远程后端都会忽略各自的静态 `url` 和 `token_env`。请移除原来的 `asr.remote.discovery_url`。如果另有可信的 ASR 固定备用入口，可显式配置 `asr.remote.fallback_url`。设备不会从 `/voice/endpoint` 推导音频上传路径。

```yaml
voice:
  discovery_url: https://gateway.example.com/voice/endpoint
  token_env: CATMAN_IO_VOICE_TOKEN
asr:
  backend: remote
tts:
  backend: remote
```

## 声纹协议

部署时先重建 ASR 容器。已有合部署可在 `deploy/voice` 运行
`docker compose up -d --build --wait --no-deps sensevoice`。检查 8767 的 `/healthz` 中有
`"speaker":"campplus-zh-en-advanced-v1"`，再让网关公布 `services.speaker`，最后在设备上启用
[`voiceprint.enabled`](../../docs/voiceprint.md)。ASR 就绪而声纹未就绪时，省略 `speaker`。
客户端只消费网关返回的完整地址。旧设备忽略新增项，老网关缺少这一项时新设备以访客继续。

WebSocket `/v1/speaker` 使用和 ASR 相同的 Bearer、独立的连接名额（上限同 `--max-clients`）和心跳。
每次请求只发一条二进制消息，前 16 字节是随机编号，余下为 16 kHz 单声道 PCM16LE，
允许 3,200 至 32,000 个采样点。正常设备每次真实唤醒最多发送 23,040 个采样点，录入流程每次叫醒各发一条。
每条连接同一时间只有一个请求，无需 `reset`，不同唤醒之间复用连接。

成功返回一条 JSON 文本消息。下例省略了实际向量。

```json
{"op":"result","id":"c27d7d8c8aa30ae7c7eeace59f817c48","model":"campplus-zh-en-advanced-v1","samples":23040,"embedding":"…"}
```

`id` 是请求编号的小写十六进制。向量是 192 个小端 float32，L2 归一化，768 字节按标准 Base64 编码。
设备校验编号、版本、采样数、长度、有限性和范数。不能复用模型标识来替换不兼容的权重。
忙碌、静音或推理失败时，同编号、模型和采样数随 `error` 返回，值分别为 `busy`、`no_voice`、
`inference_failed`。服务忙时直接拒绝，设备不排队或补发。错误帧返回 `invalid_request` 或
`invalid_pcm` 后关闭连接，超大帧可直接关闭。声纹失败不影响 ASR、TTS 或 Live 路由。

## 固定地址或 SSH 隧道

没有发现网关时，省略 `voice`。通过两条 SSH 转发连接 VPS 的回环端口，或将下例的两个地址分别替换成可直连的 HTTPS 地址。沿用不同凭据时，将两处 `token_env` 分别改为 `CATMAN_IO_ASR_TOKEN` 和 `CATMAN_IO_TTS_TOKEN`。原有的 [ASR 独立发现](../sensevoice/README.md#地址发现)也可以与静态 TTS 搭配。

```yaml
asr:
  backend: remote
  remote:
    url: http://127.0.0.1:8767/v1/asr
    token_env: CATMAN_IO_VOICE_TOKEN
tts:
  backend: remote
  remote:
    url: http://127.0.0.1:8768/v1/tts
    token_env: CATMAN_IO_VOICE_TOKEN
```

如果也要开启声纹，增加以下配置。对应凭据仍取自 `voice.token_env`，
默认 `CATMAN_IO_VOICE_TOKEN`，可设为与独立 ASR 相同的环境变量名。

```yaml
voiceprint:
  enabled: true
  url: http://127.0.0.1:8767/v1/speaker
```

## 设备验收

在安装了当前版 catman-io 的设备上执行。`[remote]` 即可使用两路远程协议，声卡、Live 和 Edge 分别需要 `[audio]`、`[live]` 和 `[tts]`。将选好的设备配置保存为 `config.yaml`。设备令牌文件只存令牌原文，建议权限 600。环境变量有值时优先于对应的 `*_FILE`。

```sh
export CATMAN_IO_VOICE_TOKEN_FILE=/mnt/usb/catman-io/voice.token
catman-io say -c config.yaml -o demo.wav '早晨呀。要計幾耐呀？'
catman-io asr -c config.yaml demo.wav
catman-io run -c config.yaml
```

`say` 和 `asr` 各自是一次独立诊断，只有 `run` 和网页对话管线在启动时共享发现。`--live-only` 跳过 ASR，远程 TTS 仍可播报。`--no-tts` 关闭合成。要把某一路换回设备自带的其他后端，直接修改该路的 `backend`。无需更改另一条连接的配置。

## 接入其他提供方

设备使用 [ASR v1](../sensevoice/README.md) 和 [TTS v1](../pokka/README.md)。兼容这两套协议的服务可以直接登记在网关里。供应商自有协议可在 Voice 侧适配，供应商凭据由服务端保存。仓库中的 `make_app` 已允许注入推理实现。

| 服务入口 | 提供方接口 | 设备看到的结果 |
|---|---|---|
| `catman_io.asr.server.make_app(recognizer, token, model_id=...)` | `transcribe(audio)` 接收 16 kHz 单声道 int16 数组，返回 `Transcript`，应明确设置语种，无法判断时用 `unknown` | 统一的语种、转写、采样数、推理耗时，沿用试算与 `reset/ready` |
| `catman_io.tts.server.make_app(model, token, model_id=..., lang="yue", voice=...)` | `stream(text)` 逐块产出 16 kHz 单声道 s16le 字节，取消时释放推理资源 | 按句 `start`、二进制 PCM、`done` 或其他终态 |

每个合成实例绑定一个默认音色。设备的 `tts.remote.voice` 默认为空，使用实例默认值。固定音色时需与实例约定一致。当前随附镜像仍分别加载 SenseVoice 和 Pokka，其他供应商需要提供相应的适配实现和启动入口。

## 维护

- 仅升级合成容器可在 `deploy/voice` 下执行 `docker compose up -d --build --wait --no-deps pokka`。临时停用合成运行 `docker compose stop pokka`，不会关闭 ASR。`docker compose down` 停止整个项目。
- 需要同域名时，复用已有 HTTPS 反向代理，将 `/v1/asr` 和 `/v1/speaker` 转到 8767，`/v1/tts` 转到 8768。各路都需要转发 Authorization 和 WebSocket Upgrade。两个 `/healthz` 应分别探活。动态地址发现属于外部网关，本部署包不提供公网入口、证书或发现服务。
- ASR 继续沿用[原有协议和设备配置](../sensevoice/README.md)。TTS 的[请求格式、错误码和验收工具](../pokka/README.md)独立于设备。启动服务不会自动更改小猫人的输出音色。
