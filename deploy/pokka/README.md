# 在 VPS 上部署 Pokka 粤语合成

本服务提供 Pokka 1.1 Full Q8 CPU 推理，语言为 `yue`，音色为 `ko-f`。模型随镜像构建，启动时校验文件并用固定粤语短句预热。运行时直接读取镜像内的模型，不需要 GPU、声卡、Hugging Face 令牌或 Gemini 密钥。

## 快速启动

在仓库或部署包的根目录运行，需 Docker Compose v2 和 BuildKit，首次构建需要访问 Docker Hub、PyPI 与 Hugging Face。两种方式任选其一。

| 使用场景 | 启动命令 | 日常管理目录 |
|---|---|---|
| 只跑 Pokka，或机器已在跑 ASR | `./deploy/pokka/up` | `deploy/pokka/` |
| 新机器同时跑 ASR 和 TTS | `./deploy/voice/up` | [deploy/voice/](../voice/README.md) |

已有 ASR 时只新增 Pokka 即可。两种方式使用相同的默认 TTS 端口，不要同时启动。下文命令以独立部署为例，合部署时换到 `deploy/voice` 目录执行。

```sh
./deploy/pokka/up
cd deploy/pokka
docker compose ps
curl -fsS http://127.0.0.1:8768/healthz
docker compose exec -T pokka python probe.py > demo.wav
docker compose exec -T pokka python probe.py '早晨呀！' '聽日朝早可能會落雨，記住帶遮呀！' > weather.wav
```

`probe.py` 在容器内读取令牌，通过真实 WebSocket 逐句合成。默认连续合成「要計幾耐呀？」和「好，五分鐘後叫你。」。标准输出只写 16 kHz、单声道、16 位 WAV，终端显示每句首包、合成总耗时、音频时长和 RTF。保留 `-T`，不要把标准错误合并到 WAV。没有图形界面时可以直接把音频保存到本地电脑。

```sh
ssh user@your-vps 'cd ~/catman-voice/deploy/pokka && docker compose exec -T pokka python probe.py' > demo.wav
```

设备端默认仍用 Edge。在安装了 `catman-io[remote]` 的设备上，将下列配置合并到 `config.yaml`，使用本机服务或 SSH 隧道试音。公网连接请改成受信的 HTTPS 直连地址。也可同时配置 [Voice 统一发现](../voice/README.md#统一发现)。服务没有托管网页，浏览器直接访问 WebSocket 路径不能试听。已有统一发现入口时，可在开发机启动[浏览器试听页](../voice/README.md#浏览器试听)。

```yaml
tts:
  backend: remote
  remote:
    url: http://127.0.0.1:8768/v1/tts
    token_env: CATMAN_IO_TTS_TOKEN
    lang: yue
    voice: ""                # 使用服务端默认的 ko-f
    fallback_to_edge: false
```

```sh
export CATMAN_IO_TTS_TOKEN_FILE=/mnt/usb/catman-io/tts.token
catman-io say -c config.yaml -o demo.wav '早晨呀！要計幾耐呀？'
```

默认等待第一个非空音频包最多 2 秒，后续每包和结束事件最多 2 秒，可分别用 `tts.remote.first_audio_timeout` 和 `tts.remote.packet_timeout` 调整。`tts.timeout` 默认 10 秒，限制单句总耗时。设备缓存不保存该路的对话语音。

`tts.remote.startup_buffer_ms` 控制句首缓冲，默认攒够 100 ms 的音频即起播，设为 `0` 可首包即播。缓冲按收到的音频时长计算，不额外等待。起播后逐包播放，短句未攒够时收到 `done` 就播放。

默认不向 Edge 转发文本。显式启用 `fallback_to_edge` 时需要额外安装 `[tts]`，仅在本句尚未提交给播放器且发生超时、掉线、服务忙等暂时故障时尝试 Edge。鉴权失败、协议错误、打断和已经开始播放的半句都不会从头重播。合成故障不会重新调用动作。

## 配置

启动脚本会在首次运行且未提供令牌时创建当前部署目录的 `.env`，权限为 600。已有文件不会被改写。令牌由 `CATMAN_IO_TTS_TOKEN` 提供，16 到 256 个不含空格的可见 ASCII 字符。若自行创建 `.env`，请同时配置该变量。不要把令牌写入镜像、URL、日志或版本库。`docker compose config` 可能展开机密值，只检查配置请用 `docker compose config -q`。

| 变量 | 默认值 | 用途 |
|---|---|---|
| `TTS_THREADS` | `2` | Pokka 的 Rayon 推理线程数。正整数或 `auto`，自动模式按 CPU 亲和性与可见 cgroup v1/v2 配额取较小值 |
| `TTS_CPU_LIMIT` | `0` | Compose 的 CPU 配额，0 表示不额外设限。显式线程数不随配额缩小 |
| `TTS_MAX_CLIENTS` | `4` | WebSocket 连接数上限，包含空闲连接。只有一个推理任务能同时运行 |
| `TTS_PORT` | `8768` | 宿主机回环端口，容器内仍为 8768 |

可在现有 `.env` 内追加这些变量。修改后在对应目录执行 `./up`。容器运行身份为 `65532:65532`，文件系统只读，内存上限 1536 MiB，`/tmp` 是 16 MiB 的临时文件系统。`docker compose logs --tail 50 pokka` 查看启动和错误类别，`docker compose stop pokka` 只停合成。

高级用法可直接运行镜像，服务进程也支持从 `CATMAN_IO_TTS_TOKEN_FILE` 指向的文件读取纯令牌，环境变量优先。使用文件时需只读挂载并允许容器用户读取。随附 Compose 使用环境变量。运行时参数 `--threads` 优先于 `TTS_THREADS`。

## WebSocket v1

`GET /healthz` 仅供内部探活。权重、词典和音色校验通过，预热输出非静音 PCM 后才开始监听。

```json
{"status":"ok","model":"pokka-1.1-q8","lang":"yue","voice":"ko-f"}
```

`GET /v1/tts` 升级为 WebSocket，握手使用 `Authorization: Bearer <token>`。缺少或错误令牌返回 401，连接名额用尽返回 503。默认只监听宿主的回环地址。跨机器请使用 SSH 隧道或支持 Upgrade 的 HTTPS 反向代理，转发 Authorization，空闲超时建议至少 90 秒。空闲时服务约每 25 秒发送 WebSocket Ping，客户端应应答 Pong。动态实例由网关的 `GET /voice/endpoint` 在 `services.tts` 里返回完整直连地址。

**跨句复用同一连接。** 每句使用新的 ID，收到终态再发下一句。设备先发一个 JSON 文本帧。

```json
{"op":"synthesize","id":"r7","text":"要計幾耐呀？","lang":"yue","voice":"ko-f"}
```

`id` 用 1–64 个英文字母、数字、点、下划线或连字符。`text` 最多 300 个 Unicode 字符，至少含一个字母、汉字或数字。`lang` 和 `voice` 可省略，传入时只接受上例的值。禁止指定音色文件路径或附加推理参数。单个上行消息限制为 8 KiB。

1. 接单后先发 `{"op":"start","id":"r7","model":"pokka-1.1-q8","voice":"ko-f","format":"s16le","rate":16000,"channels":1}`。这只确认格式，首音频从第一个二进制帧计时。
2. 随后是无 WAV 头的 PCM 二进制帧，每帧最多 64 KiB，长度为偶数。每句独立进行 24→16 kHz 流式重采样，正常结束时送出最后的延迟样本。音频上限 60 秒。网络发送受阻时不继续拉取下一包，写入超时会关闭连接。
3. 正常终态形如 `{"op":"done","id":"r7","samples":24000}`。`samples` 为该句所有二进制字节数的一半。收到后可直接发下一句，无需 ASR 的 `reset`。
4. 打断时设备先停播，再发 `{"op":"cancel","id":"r7"}`，丢弃在途音频，等 `{"op":"cancelled","id":"r7"}`。原生推理在包边界退出。若 `done` 已发出，迟到的取消不会产生第二个终态。

错误终态示例为 `{"op":"error","id":"r7","code":"busy"}`。连接可继续使用。若收到了部分 PCM 才失败，客户端应丢弃未播完的部分，避免从头重复播报。

| 错误码 | 含义 |
|---|---|
| `busy` | 另一个请求正在占用模型，未排队 |
| `invalid_request`、`text_too_long` | 字段、文本、语种、音色或文本长度不符合约定 |
| `empty_audio`、`audio_too_long`、`inference_failed` | 无音频、超出时长限制或推理失败 |

发二进制请求、非法 JSON 或 ID、复用上一句 ID、同连接交叠请求、取消错误 ID 都会关闭连接（1008）。服务下线时使用 1001。连接断开或超时后不要复用残余 PCM。服务不保存文本或音频，容器内测试工具仅把接收的音频输出到标准输出。

## 模型与音色来源

- [Pokka Full Q8 固定版本](https://huggingface.co/bgub/pokka/tree/1d01f1defb43f71f35869675f0dd00be3a366ed1/pokka-q8)，[文件校验清单](../../catman_io/tts/pokka_model.py)。运行时使用独立 Python 3.13 和 `pokka-tts==1.2.0`，设备不需要这些推理依赖。
- [ko-f 预设](https://huggingface.co/bgub/pokka/blob/1d01f1defb43f71f35869675f0dd00be3a366ed1/pokka-q8/voices/ATTRIBUTION.md)来自 Yuma Koizumi 等人的 [FLEURS-R](https://huggingface.co/datasets/google/fleurs-r)（Google，`ko_kr/dev/5195074686645163779.wav`，说话人 1572，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）。使用此预设合成新的粤语语音并重采样。镜像内保留 `/model/voices/ATTRIBUTION.md` 与 `/model/assets/` 中的署名。
