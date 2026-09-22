# miniLLM

一个轻量级、高性能的大语言模型推理引擎，提供 OpenAI 兼容的 API 接口。

## 📑 目录

- [✨ 核心特性](#-核心特性)
- [🚀 快速开始](#-快速开始)
- [🔀 Tensor Parallelism](#-tensor-parallelism)
- [🔌 使用 API](#-使用-api)
- [📋 支持的模型](#-支持的模型)
- [🏗️ 架构概览](#️-架构概览)
- [🎯 性能特性](#-性能特性)
- [🧪 测试与代码质量](#-测试与代码质量)
- [📦 部署](#-部署)
- [🛠️ 故障排除](#️-故障排除)
- [📊 项目状态](#-项目状态)

## ✨ 核心特性

- **🚀 Continuous Batching** - 动态批处理，自动管理请求队列，最大化 GPU 利用率
- **💾 PagedAttention** - 高效的 KV Cache 管理，支持 Triton 优化内核
- **🔌 OpenAI 兼容 API** - 兼容 OpenAI SDK，可直接替换 base_url
- **📡 流式输出** - 支持 Server-Sent Events (SSE) 实时响应
- **🛠️ 命令行工具** - 一行命令启动推理服务
- **🐳 Docker 支持** - 开箱即用的容器化部署

> ℹ️ Chat 接口（`/v1/chat/completions`，含流式）当前整体停用，请求返回 `501`，
> 由 `minillm/server/routes.py` 的 `ENABLE_CHAT_API` 开关控制；停用期间请使用
> `/v1/completions`。

## 🚀 快速开始

### 安装

要求 Python 3.12，推荐使用 [uv](https://github.com/astral-sh/uv)：

```bash
git clone https://github.com/ker-zhao/miniLLM.git
cd miniLLM

source .venv/bin/activate                  # 激活虚拟环境（推荐）
uv pip install -e ".[dev,test,server]"     # 安装全部依赖
```

按需裁剪：只用核心推理 `uv pip install -e .`，HTTP 服务需要 `uv pip install -e ".[server]"`，
测试需要 `uv pip install -e ".[test]"`。

### 启动服务

两种启动方式等价，都走同一套启动逻辑（自举、建应用、停机收尾）：

```bash
# 方式一：命令行参数
minillm serve --model /path/to/model

# 完整参数示例
minillm serve \
    --model /path/to/qwen-1.8B \
    --host 0.0.0.0 \
    --port 8000 \
    --device cuda \
    --max-concurrent 8 \
    --max-model-len 2048 \
    --max-batch-tokens 2048 \
    --scheduling-policy fcfs
```

```bash
# 方式二：环境变量（适合 IDE 断点调试，参数写在 .env.local 里）
cp .env.example .env.local          # 至少填写 MINILLM_MODEL_PATH
set -a; source .env.local; set +a   # 终端里手动注入环境变量
python -m minillm.server
```

`.env.local` 由 IDE（`.vscode/launch.json` 的 `envFile`）自动注入，代码里不读 dotenv；
终端里直接运行方式二需要先 `set -a; source .env.local; set +a`。两种方式支持同一组开关，
对应关系是 `--tp-size` ↔ `MINILLM_TP_SIZE`、`--max-batch-tokens` ↔
`MINILLM_MAX_BATCH_TOKENS`、`--disable-cors` ↔ `MINILLM_DISABLE_CORS`，完整清单见
`.env.example` 与 `minillm/launcher.py`。

### 启动参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model` | (必需) | 模型路径 |
| `--host` | 0.0.0.0 | 监听地址 |
| `--port` | 8000 | 监听端口 |
| `--device` | cuda | 运行设备 (cuda / cuda:N / cpu) |
| `--max-concurrent` | 8 | 最大并发请求数 |
| `--max-model-len` | 2048 | 最大模型长度 |
| `--max-batch-tokens` | 2048 | 最大批次 token 数 |
| `--scheduling-policy` | fcfs | 调度策略 (fcfs / priority) |
| `--tp-size` | 1 | 张量并行度（别名 `--tensor-parallel-size`） |
| `--tp-backend` | auto | 集合通信后端 (auto / nccl / gloo) |
| `--disable-cors` | 关闭 | 禁用 CORS |
| `--reload` | 关闭 | 自动重载（开发模式，与 `--tp-size > 1` 不兼容） |
| `-v` / `--verbose` | 关闭 | 详细日志 |

> ⚠️ `-v/--verbose` 是**顶层参数**，必须写在子命令之前：`minillm -v serve --model ...`
> 正确；`minillm serve --model ... --verbose` 会报 `unrecognized arguments: --verbose`。

### 验证服务

```bash
curl http://localhost:8000/health
# {"status":"healthy","model":"qwen-1.8B","device":"cuda"}

curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen","prompt":"从前有座山","max_tokens":10}'
```

Swagger 文档：<http://localhost:8000/docs>

## 🔀 Tensor Parallelism

把模型按层内维度切到多张卡上，每张卡只存 `1/N` 的权重：

```bash
# 2 卡张量并行
minillm serve --model /path/to/qwen-1.8B --tp-size 2

# env 启动方式同样支持（.env.local 里写 MINILLM_TP_SIZE=2）
python -m minillm.server

# 也支持直接用 torchrun
torchrun --nproc_per_node=2 -m minillm.cli.main serve --model /path/to/model --tp-size 2
```

`--tp-size > 1`（或 `MINILLM_TP_SIZE > 1`）时会自动以 torchrun 拉起 N 个进程
（每进程一张卡，NCCL 通信），只有 rank 0 提供 HTTP 服务，其它 rank 参与集合通信。
自举时 env 入口会重启 `minillm.server`（配置随环境变量继承），CLI 入口会重启
`minillm.cli.main serve` 并原样转发参数。

**切分方式**（Megatron 风格）：Q/K/V 按 head 切、`c_proj`/`down_proj` 行并行 +
all-reduce、`gate`/`up_proj` 列并行、`wte`/`lm_head` 按词表切、KV cache 按 head 切，
RMSNorm 与 RoPE 表复制。

**当前限制**：只支持 Qwen1；`vocab_size`、`num_attention_heads`、
`num_key_value_heads`、MLP 中间维都必须能被 `tp_size` 整除（第一版不做 padding）；
与 `--reload` 不兼容。

**单卡模拟**：NCCL 会拒绝两个 rank 落在同一张卡上，所以单卡验证需显式指定
绝对设备并用 gloo：

```bash
minillm serve --model /path/to/model --tp-size 2 --device cuda:0 --tp-backend gloo
```

这能验证控制流与数值正确性，但**不代表 NCCL 路径已被验证**。

**验证工具**：

| 命令 | 作用 |
|---|---|
| `pytest tests/test_tp_equivalence.py` | TP=2 与 TP=1 的 logits / greedy 输出对比（真实模型） |
| `pytest tests/test_tp_control_flow.py` | 请求广播、abort、停机对齐（微型模型，秒级） |
| `pytest tests/distributed/` | 切分逻辑（纯 CPU，无需多进程） |
| `torchrun --nproc_per_node=2 scripts/tp_smoke_test.py --model <path> --device cuda:0 --backend gloo` | 手动端到端：参数量、all-gather、生成 |
| `scripts/check_tp_shutdown.sh <model>` | 手动验证向 torchrun 发 SIGTERM 后所有 rank 干净退出 |

## 🔌 使用 API

### OpenAI SDK

```bash
pip install openai
```

```python
import openai

# api_key 任意填一个非空值
client = openai.OpenAI(base_url="http://localhost:8000/v1", api_key="dummy")

# 非流式（chat 接口停用中，使用 completions）
response = client.completions.create(
    model="qwen-1.8B",
    prompt="从前有座山",
    max_tokens=100,
    temperature=0.7,
)
print(response.choices[0].text)

# 流式输出
stream = client.completions.create(
    model="qwen-1.8B",
    prompt="讲个故事",
    stream=True,
    max_tokens=200,
)
for chunk in stream:
    if chunk.choices[0].text:
        print(chunk.choices[0].text, end="", flush=True)
```

### curl

```bash
# 非流式
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen","prompt":"从前有座山","max_tokens":100}'

# 流式（SSE）
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen","prompt":"写个故事","stream":true,"max_tokens":200}'
```

### 示例代码

```bash
python examples/simple_client.py                  # 批量补全（默认，chat 停用期间的推荐路径）
python examples/simple_client.py chat             # 交互式聊天（chat 接口恢复后才能用）
python examples/http_client.py                    # HTTP 客户端示例
python examples/test_server.py                    # 服务端完整测试
python examples/scheduler_demo.py                 # 直接使用 Engine / Scheduler
python examples/benchmark_continuous_batching.py  # Continuous Batching 基准
```

### API 端点

| 端点 | 方法 | 说明 |
|------|------|------|
| `/v1/chat/completions` | POST | Chat API（当前停用，返回 501） |
| `/v1/completions` | POST | 文本补全 API |
| `/v1/models` | GET | 模型列表 |
| `/v1/models/{model_id}` | GET | 单个模型信息 |
| `/health` | GET | 健康检查 |
| `/stats` | GET | 统计信息 |
| `/stats/reset` | POST | 重置统计信息 |
| `/docs` | GET | Swagger API 文档 |

### 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `model` | string | 必需 | 模型名称 |
| `max_tokens` | integer | 128 | 最大生成 token 数 (1-2048) |
| `temperature` | float | 1.0 | 温度参数 (0-2.0) |
| `top_p` | float | chat 1.0 / completions 0.95 | Top-p 采样 (0-1.0) |
| `top_k` | integer | -1 | Top-k 采样 (-1 表示禁用) |
| `stream` | boolean | false | 是否流式输出 (SSE) |
| `stop` | string/array | null | 停止字符串（可传多个，全部生效） |
| `n` | integer | 1 | 生成数量（当前仅支持 1） |

Completions 特有参数：

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `prompt` | string/array | 必需 | 输入提示 |
| `echo` | boolean | false | 是否回显输入 |

**`stop` 语义说明**：

- 停止字符串按完整 token 序列匹配（多 token 的字符串不会只匹配其中一部分）
- 数组中同时命中多个时，取最长匹配
- **命中的停止文本不会出现在输出里**（流式与非流式一致）
- 流式为保证不泄漏停止文本，会最多延迟 `max_stop_len` 个 token

### 监控

```bash
curl http://localhost:8000/health
# {"status":"healthy","model":"qwen-1.8B","device":"cuda"}

curl http://localhost:8000/stats
# {"engine":{"num_waiting":0,"num_running":2,"num_finished":100},
#  "service":{"total_requests":100,"total_tokens_generated":5000,
#             "total_time":120.5,"avg_tokens_per_second":41.5}}

curl -X POST http://localhost:8000/stats/reset
```

## 📋 支持的模型

- **Qwen1** - 已测试 Qwen-1.8B；支持张量并行与 Triton 算子
- **Qwen3.5** - GDN 注意力 + 新的 RoPE 实现，已接入 HTTP 服务
- 支持 SafeTensors 与 PyTorch 权重格式，自动处理模型分片与权重映射
- 模型注册表位于 `minillm/models/__init__.py`，按 `config.json` 的 `architectures`
  字段选择实现；当前 `minillm/models/` 下只有 `qwen/` 与 `qwen3_5/`，Llama 尚未实现

## 🏗️ 架构概览

```
用户请求
    ↓
FastAPI HTTP 服务 (server/)
    ↓
InferenceService (service/：参数验证、统计)
    ↓
AsyncEngine (请求队列 + 单个后台工作线程)
    ↓
Engine (scheduler/ + core/：Continuous Batching)
    ↓
Model (attention/：PagedAttention)
    ↓
响应 (JSON / SSE 流式)
```

**项目结构**：

```
minillm/
├── cli/                  # 命令行工具
├── server/               # HTTP API 服务（路由 / schemas / SSE）
├── service/              # 服务层封装（InferenceService / ModelManager）
├── async_engine.py       # 请求队列 + 后台工作线程
├── engine.py             # 推理引擎入口（Scheduler + ModelRunner）
├── core/                 # ModelRunner（Continuous Batching）
├── scheduler/            # 请求调度器（FCFS / Priority）
├── attention/            # PagedAttention（naive / Triton / unified）
├── distributed/          # 张量并行（切分层、集合通信、控制流）
├── generation/           # 文本生成逻辑与采样
├── layers/               # 可复用层（RMSNorm / MLP / RoPE / GDN）
├── triton_ops/           # Triton 算子（RMSNorm / RoPE / SwiGLU）
├── models/               # 模型实现（qwen/、qwen3_5/）
├── model_loader/         # 模型加载器
├── tokenizer/            # TokenizerWrapper
└── utils/                # 日志等通用工具
```

**关键设计**：

- **AsyncEngine 线程模型**：多个 HTTP 线程并发提交请求到队列，单个后台工作线程运行
  统一的生成循环；非流式请求通过 `Future` 返回，流式请求通过 `Queue` 逐 token 返回。
- **Continuous Batching**：`Sequence` 跟踪每个请求状态，`SequenceBatch` 支持动态增删；
  每个 forward 后立即释放已完成序列的资源，新请求可随时加入当前批次。
- **PagedAttention**：KV Cache 切成固定大小 block（通常 16 token），`BlockManager` /
  `BlockTable` 跟踪物理 block 分配；prefill 填充初始 prompt 的 KV，decode 逐 token 复用。
- **Triton 算子开关**：`MINILLM_USE_TRITON_OPS`（留空/`1` 启用，`0` 关闭），关闭或运行在
  CPU 上时自动回退 torch 参考实现，两条路径数值等价
  （见 `tests/test_triton_ops_integration.py`）。
- **模型精度**：`load_model(dtype=None)` 时跟随 config 的 `torch_dtype`
  （Qwen1 / Qwen3.5 为 float16）；KV cache dtype 跟随模型实际 dtype；RoPE 的
  `inv_freq` 与 cos/sin 表始终保持 fp32；采样前 logits 统一升到 fp32。
- **张量并行注意**：模型前向只能由 `AsyncEngine` 的 worker 线程执行，其它线程跑前向会
  发起无人匹配的集合通信导致所有 rank 挂死。

## 🎯 性能特性

### Continuous Batching

- 短请求完成后立即释放资源
- 新请求可以立即加入当前批次
- 自动平衡吞吐量和延迟

### PagedAttention

- 避免内存碎片和预分配浪费
- 支持动态序列长度
- Triton 优化的高性能内核

## 🧪 测试与代码质量

```bash
# 快速测试（跳过需要加载真实模型的慢速测试）
pytest -m "not slow"

# 全量测试（需要数 GB 内存/显存，不要并行运行慢速测试）
pytest tests/

# 重点子集
pytest tests/test_scheduler.py -q
pytest tests/attention/

# 代码质量
ruff check . && ruff format .
mypy .
pre-commit run --all-files     # 提交前必跑
```

测试标记：`slow`（加载真实模型）、`integration`、`semantic`、`comparison`。
慢速模型测试会加载数 GB 权重，**不要并行运行**（`-n auto` 会同时加载多份模型导致 OOM）。

## 📦 部署

### Docker

```bash
docker build -t minillm:latest .

# CPU
docker run -d --name minillm -p 8000:8000 \
  -v /path/to/model:/models minillm:latest \
  --model /models/qwen-1.8B --device cpu

# GPU（需要 nvidia-container-toolkit）
docker run -d --name minillm --gpus all -p 8000:8000 \
  -v /path/to/model:/models minillm:latest \
  --model /models/qwen-1.8B --device cuda
```

### Docker Compose

```bash
# 先修改 docker-compose.yml 里的模型挂载路径与 --model
docker compose up -d
```

### systemd

```ini
[Unit]
Description=miniLLM Inference Server
After=network.target

[Service]
User=your-user
WorkingDirectory=/path/to/miniLLM
Environment="PATH=/path/to/venv/bin"
ExecStart=/path/to/venv/bin/minillm serve --model /path/to/model --host 0.0.0.0 --port 8000
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload && sudo systemctl enable --now minillm
sudo journalctl -u minillm -f
```

### Nginx 反向代理

```nginx
upstream minillm { server 127.0.0.1:8000; }

server {
    listen 80;
    server_name your-domain.com;

    location / {
        proxy_pass http://minillm;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;

        # 流式（SSE）必须禁用缓冲，否则输出会被攒到最后一次性返回
        proxy_buffering off;
        proxy_cache off;

        proxy_read_timeout 300s;
        proxy_send_timeout 300s;
    }
}
```

### 参数调优

```bash
# 提升吞吐（短文本、请求多）
minillm serve --model /path/to/model --max-concurrent 16 --max-batch-tokens 4096

# 降低延迟（长文本）
minillm serve --model /path/to/model --max-concurrent 4 --max-batch-tokens 1024

# 多租户按优先级调度
minillm serve --model /path/to/model --scheduling-policy priority

# 多卡：每张卡只存 1/N 权重
minillm serve --model /path/to/model --tp-size 2
```

服务是单进程模型，并发靠 Continuous Batching 实现，不要靠多 worker 提并发
（每个进程都会加载一份完整模型，显存成倍增长）。

## 🛠️ 故障排除

| 现象 | 处理 |
|------|------|
| `minillm: command not found` | 安装 server 组件 `uv pip install -e ".[server]"`，或直接 `python -m minillm.cli.main serve --model /path/to/model` |
| `unrecognized arguments: --verbose` | `-v/--verbose` 是顶层参数，写成 `minillm -v serve ...` |
| 端口被占用 | 换端口 `--port 8001`，或 `netstat -tlnp \| grep 8000` 查占用进程 |
| CUDA 内存不足 | 降 `--max-concurrent` / `--max-batch-tokens` / `--max-model-len`，或改用 `--device cpu` |
| 模型加载失败 | 确认目录含 `config.json` 与权重文件（`*.safetensors` 或 `*.bin`，分片时还需 `model.safetensors.index.json`） |
| TP 启动失败或挂死 | 单卡验证用 `--device cuda:0 --tp-backend gloo`；NCCL 拒绝两个 rank 共用一张卡；`--tp-size > 1` 时不能用 `--reload`；前向只能跑在 AsyncEngine worker 线程 |
| 流式输出被攒批 | 反向代理关闭缓冲（Nginx `proxy_buffering off`） |
| 流式中文出现 `�` | 已修复（按 token 字节增量解码）；若复现请附 prompt 与 tokenizer 版本 |

## 📊 项目状态

### ✅ 已完成

- HTTP API 服务（OpenAI 兼容；chat 接口暂由 `ENABLE_CHAT_API` 开关停用）
- 命令行工具与 env（`.env.local`）双入口
- Continuous Batching、PagedAttention（Triton 内核）
- 流式输出（SSE）与停止序列（`stop`）
- 多种采样策略（Greedy / Temperature / Top-K / Top-P）
- 调度策略（FCFS / Priority）
- Tensor Parallelism（Megatron 风格层内切分，当前支持 Qwen1）
- Triton 算子（RMSNorm / RoPE / SwiGLU，可回退 torch 参考实现）
- Qwen3.5 模型支持（GDN 注意力）
- Docker 部署支持

### 🚧 计划中

- 修复并重新开放 Chat Completions 接口（`ENABLE_CHAT_API`）
- 认证中间件、多模型管理与热加载
- WebSocket 支持、模型量化、FlashAttention 优化

## 🤝 贡献

欢迎提交 Issue 和 Pull Request；提交前请运行 `pre-commit run --all-files`。

## 📄 许可证

本项目仅用于学习和研究目的。
