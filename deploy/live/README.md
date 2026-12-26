# USB 小主机的 Live 试用入口

这套脚本用于已有 `/mnt/usb/catman-io` 运行环境的小主机。浏览器提供麦克风和扬声器，
小主机负责唤醒、切句、Gemini 4 Live、动作和 Edge TTS。在有代理的电脑上用 Python 3 运行仓库里的客户端。

```bash
python3 scripts/live_usb.py root@hostname
```

`hostname` 换成已验证主机密钥、可免交互 SSH 登录的小主机地址。默认使用本机
`127.0.0.1:8001` 的 HTTP 代理连接 Google，Edge TTS 由小主机直连。要更改代理或网页端口，
用 `--proxy-port 端口` 或 `--port 端口`。若网络要求 Edge 也走代理，可从小主机
`live/run` 的 `NO_PROXY` 中移除 `speech.platform.bing.com`。
脚本从 `GEMINI_API_KEY` 或 `GEMINI_API_KEY_FILE` 取密钥。默认读当前目录的
`gemini-aistudio-apikey.txt`，文件只放一行原始密钥。

1. 看到地址后，在运行客户端的电脑上打开 [对话页](http://127.0.0.1:8765/dialog)，点击「开始」。
   第一次连接时需要加载模型，请等「就绪」再说话。
2. 可以说「小貓人」，也可按「按钮唤醒」。说句普通话，再按教给你的粤语说一遍。
3. 试用结束后在终端按 Ctrl+C。脚本会关闭控制管道和两条隧道，服务退出后 Docker 自动删除容器。
   只关闭页面会结束该页面的会话和计时器，网页服务仍在等待连接。默认只允许一个页面启用麦克风，
   切换到另一个页面前点「停止」，给服务留一两秒释放模型。

已预置样本时也可跳过浏览器。每次会启动独立的临时容器，消耗一次新的 Live 连接。
`yue` 是「唔該幫我計五分鐘呀」，`short` 是更难区分语种的「幫我計五分鐘」，
`mandarin` 是普通话十分钟计时，`compound` 是用粤语同时询问时间和日期。

```bash
python3 scripts/live_usb.py root@hostname --sample yue
```

样本命令只做单回合检查，独立关闭文字记忆，不读取或写入日常对话，退出时计时器随进程释放。回答写入 USB 的 `runtime/live-reply.wav`，
下次样本检查会覆盖这个文件。脚本检查计时器和查询的工具记录，动作不符合预期时退出码为 1。
普通话样本检查有回复且没执行动作，示范措辞还需要听取回答判断。
日志里的 `lat_first_audio_ms` 从本机判定说完开始计时。

## 运行边界

- 服务只监听主机回环地址的 18765 端口。SSH 把它转到客户端的 8765，同时把客户端的代理反向转到
  主机回环地址 18801。服务和代理都只在本次使用期间需要。启动脚本通过标准输入把密钥交给容器，
  密钥不放到远端文件、Docker 配置或命令行里。
- `run` 先检查 USB 挂载、Docker 数据目录和可用内存。只使用已有的 Python 3.11 镜像，
  限制为 384 MiB、1.15 核、48 个进程或线程，非 root 身份、只读根文件系统。唯一可写挂载为 USB 上的
  `runtime`。没有系统安装、开机自启或后台守护。
- 所有路径都以 `/mnt/usb/catman-io` 为基准。原有离线入口 `./run` 与试用版 `./live/run` 相互独立。
  镜像、`lib`、`extra`、`live/deps` 是已备好的运行环境。推理只加载唤醒和端点检测模型。
  现场规则及固定语音缓存放在 `runtime/data/live`。默认关闭录音、回合日志和管理 API。
- 对话页在 USB 的 `/mnt/usb/catman-io/runtime/data/live/` 保存两份明文，容器退出后仍然保留。
  `history.jsonl` 存最近 30 天、最多 1 MiB 的聊天历史。`memories.jsonl` 存有效期 24 小时的短期记忆和长期记忆。
  同一目录的使用者共享这两份数据。新会话会向 Google 发送未过期的记忆和近 24 小时内最多 3 轮聊天供参考。
  查阅更早的记录时会发送命中片段。
  在主机 `live/config.yaml` 设置 `live.memory.recent_turns: 0` 可关闭近期聊天的自动导入。
  如需停用文字存储和记忆工具，设 `live.memory.enabled: false` 并重启。
  要清空，请停止服务后删除两份 JSONL，若还有旧版 `memory.jsonl` 也一并清理。详见[文字记忆说明](../../docs/live.md#文字记忆)。
- 默认一次只开一个试用容器。若 SSH 异常断开后无法再次启动，先在主机上检查
  `docker ps --filter name=catman-io-trial`。确认属于本次试用后可执行 `docker stop catman-io-trial`。

## 维护已有部署

| 仓库来源 | 小主机上的位置 |
|---|---|
| `deploy/live/run`（可执行）、`deploy/live/start.py` | `live/run`、`live/start.py` |
| `config.live.yaml` | `live/config.yaml` |
| `catman_io/` 运行时包及已下载的唤醒词模型 | `live/app/catman_io/` |
| 对应容器平台的 Edge TTS、soundfile、google-re2 等额外依赖 | `live/deps/` |
| 可选的唤醒词加指令测试录音 | `live/wake-y5.wav`、`live/wake-y.wav`、`live/wake-m.wav`、`live/wake-y4.wav` |

客户端脚本只负责启动和转发。更新时在容器停止后单独同步所需文件，保留本机模型与依赖，
避免整仓复制带入密钥和训练数据。需要新环境时参阅[通用 Live 说明](../../docs/live.md)。
