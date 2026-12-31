"""Voice v1 合成协议。客户端、服务端共用限制，设备端无需导入推理引擎。"""

from catman_io.audio.frames import SAMPLE_RATE

TOKEN_ENV = "CATMAN_IO_TTS_TOKEN"
MAX_TEXT = 300
MAX_SAMPLES = 60 * SAMPLE_RATE
