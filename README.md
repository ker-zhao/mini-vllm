# miniLLM

> 一个从零实现的教学型 LLM 推理引擎：把 vLLM 的核心机制（Continuous Batching、
> PagedAttention、Triton 内核、张量并行）用 PyTorch + Triton 实现一遍，并对外提供
> OpenAI 风格的 HTTP API。

**技术栈**：Python 3.12 · PyTorch ≥ 2.0 · Triton · FastAPI / uvicorn（可选）· CUDA（GPU 推理）

## 📑 目录

- [项目定位](#-项目定位)
- [核心特性](#-核心特性)
- [支持的模型](#-支持的模型)
- [快速开始](#-快速开始)
- [API 使用](#-api-使用)
- [高级用法](#-高级用法)
- [架构与实现](#️-架构与实现)
- [性能基准](#-性能基准)
- [开发](#️-开发)
- [部署](#-部署)
- [常见问题](#-常见问题)
- [已知限制](#️-已知限制)
- [路线图](#️-路线图)
- [贡献](#-贡献)
- [许可证](#-许可证)

## 📌 项目定位

- **学习与实验**：目标是走通推理引擎的关键路径（请求调度 → 批次管理 → 分页 KV Cache →
  采样 → 流式返回），不追求生产级 SLA，接口与内部结构可能随重构调整。
- **单机优先**：单卡即可运行；多卡走 Megatron 风格的层内张量并行（当前支持 Qwen1）。
- **对标 vLLM**：模块划分与关键设计（Scheduler / BlockManager / ModelRunner / AsyncEngine）
  均参照 vLLM 的成熟实现；架构约定与开发规范见 [`CLAUDE.md`](CLAUDE.md)、
  [`AGENTS.md`](AGENTS.md)。

## ✨ 核心特性

| 能力 | 说明 |
|---|---|
| Continuous Batching | 请求动态进出批次，序列完成即释放资源；`SequenceBatch` 支持批中增删 |
| PagedAttention | block 化 KV Cache（`BlockManager` / `BlockTable`）；Qwen1 走 Triton 内核，Qwen3.5 自动回退传统 KV cache |
| Triton 内核 | paged attention（decode / prefill / unified）与 RMSNorm / RoPE / SwiGLU，可用环境变量一键回退 torch 参考实现 |
| AsyncEngine | HTTP 线程只提交请求，单个后台线程跑统一生成循环；流式与非流式共用一条调度链路 |
| HTTP API | OpenAI 风格的 `/v1/completions`、`/v1/models` 等端点，SSE 流式输出，自带 Swagger |
| 采样与停止 | Greedy（`temperature=0`）/ Temperature / Top-K / Top-P；`stop` 支持多 token 序列匹配且不出现在输出中 |
| 调度策略 | FCFS 与 Priority 两种策略 |
| 张量并行 | 层内切分（Q/K/V 按 head、`gate`/`up_proj` 列并行、`c_proj`/`down_proj` 行并行），CLI / env 自动以 `torchrun` 自举 |
| 双入口 | 命令行参数与环境变量（`.env.local`）等价；后者适合 IDE 断点调试 |
| 部署 | Dockerfile / docker-compose（**未维护、暂不可用**，见[部署](#-部署)），推荐源码或 systemd |

## 📋 支持的模型

| 模型 | `config.json` 的 architectures | 状态 | PagedAttention |
|---|---|---|---|
| Qwen1（已测 Qwen-1.8B） | `QWenLMHeadModel` | 已测试，支持张量并行 | ✅ Triton 内核 |
| Qwen3.5 | `Qwen3_5ForConditionalGeneration` | 已接入 HTTP 服务 | ⚠️ 自动回退传统 KV cache（GDN 层带 recurrent state） |
| Llama | — | 未实现 | — |

- 权重格式：SafeTensors 与 PyTorch（`*.bin`）均可，分片权重（`model-*.safetensors`）自动处理。
- 模型目录需包含 `config.json` 与权重文件；分片模型还需要 `model.safetensors.index.json`。
- 模型通过 `minillm/models/__init__.py` 的 `register_model` 按 `architectures` 字段注册；
  新增模型的步骤见 [`CLAUDE.md`](CLAUDE.md) 的「模型注册机制」。

## 🚀 快速开始

### 环境要求

| 项目 | 要求 |
|---|---|
| Python | 3.12（`requires-python = ">=3.12"`） |
| 包管理 | 推荐 [uv](https://github.com/astral-sh/uv)，`pip` 亦可 |
| 推理后端 | **推荐 NVIDIA GPU + CUDA 12.x 驱动**：PagedAttention 与 Triton 算子需要 CUDA；CPU 可加载模型并使用 torch 参考路径，但需在程序接口显式关闭 PagedAttention |
| 显存 | Qwen-1.8B fp16 权重约 3.7 GB，另需 KV cache 与批次开销；8 GB 显存可跑通，更大显存可通过 `--max-concurrent` / `--max-batch-tokens` 提升并发 |

### 安装

```bash
git clone https://github.com/ker-zhao/miniLLM.git
cd miniLLM

uv venv                    # 创建 .venv（已有虚拟环境可跳过）
source .venv/bin/activate

uv pip install -e ".[dev,test,server]"   # 最小可用安装：uv pip install -e .
```

依赖分组：`server`（FastAPI/uvicorn/SSE，HTTP 服务必需）、`test`（pytest 及插件）、
`dev`（ruff / mypy / pre-commit）。

### 启动服务

```bash
# 方式一：命令行参数
minillm serve \
    --model /path/to/qwen-1.8B \
    --host 0.0.0.0 \
    --port 8000 \
    --device cuda \
    --max-concurrent 8
```

```bash
# 方式二：环境变量（等价入口，适合 IDE 断点调试）
cp .env.example .env.local          # 至少填写 MINILLM_MODEL_PATH
set -a; source .env.local; set +a   # 终端里手动注入；IDE 由 launch.json 的 envFile 注入
python -m minillm.server
```

两条入口最终都走 `minillm/launcher.py` 的同一套启动逻辑：建模型、建应用、注册停机收尾；
张量并行时会自动以 `torchrun` 自举（CLI 入口转发原始参数，env 入口继承环境变量）。

### 第一个请求

```bash
curl http://localhost:8000/health
# {"status":"healthy","model":"<模型目录名>","device":"cuda"}

curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen","prompt":"从前有座山","max_tokens":32}'
```

> 响应中的 `model` 一律是**模型目录名**：从 HuggingFace cache 加载时会是 snapshot 的
> 哈希目录名（如 `fa6e214c...`），与请求里填的 `model` 字段无关（该字段不校验）。

交互式接口文档：<http://localhost:8000/docs>（Swagger UI，可直接发请求）

### 启动参数

CLI 参数与环境变量一一对应，完整清单见 [`.env.example`](.env.example)：

| CLI 参数 | 环境变量 | 默认值 | 说明 |
|---|---|---|---|
| `--model` | `MINILLM_MODEL_PATH` | 必需 | 模型目录（本地路径） |
| `--host` | `MINILLM_HOST` | `0.0.0.0` | 监听地址 |
| `--port` | `MINILLM_PORT` | `8000` | 监听端口 |
| `--device` | `MINILLM_DEVICE` | `cuda` | `cuda` / `cuda:N` / `cpu` |
| `--max-concurrent` | `MINILLM_MAX_CONCURRENT` | `8` | 最大并发序列数（批内上限） |
| `--max-model-len` | `MINILLM_MAX_MODEL_LEN` | `2048` | 单请求最大上下文长度 |
| `--max-batch-tokens` | `MINILLM_MAX_BATCH_TOKENS` | `2048` | 单批次 token 预算（prefill + decode） |
| `--scheduling-policy` | `MINILLM_SCHEDULING_POLICY` | `fcfs` | `fcfs` / `priority` |
| `--tp-size`（别名 `--tensor-parallel-size`） | `MINILLM_TP_SIZE` | `1` | 张量并行度，>1 时自动 torchrun 自举 |
| `--tp-backend` | `MINILLM_TP_BACKEND` | `auto` | `auto` / `nccl` / `gloo` |
| `--disable-cors` | `MINILLM_DISABLE_CORS` | 关闭 | 关闭 CORS |
| `--reload` | — | 关闭 | 开发热重载（与 `--tp-size > 1` 不兼容） |
| `-v` / `--verbose` | — | 关闭 | 详细日志 |
| — | `MINILLM_TP_TIMEOUT_S` | `180` | 集合通信看门狗超时（秒） |
| — | `MINILLM_USE_TRITON_OPS` | 启用 | 置 `0` 回退 torch 算子实现 |

> ⚠️ `-v` / `--verbose` 是**顶层参数**，必须写在子命令之前：
> `minillm -v serve --model ...` 正确；`minillm serve --model ... --verbose` 会报
> `unrecognized arguments: --verbose`。

## 🔌 API 使用

### 端点总览

| 端点 | 方法 | 说明 |
|---|---|---|
| `/v1/completions` | POST | 文本补全（当前唯一可用的生成接口） |
| `/v1/chat/completions` | POST | Chat 接口，**当前停用**，直接返回 `501`（开关：`minillm/server/routes.py` 的 `ENABLE_CHAT_API`） |
| `/v1/models` | GET | 模型列表 |
| `/v1/models/{model_id}` | GET | 单个模型信息 |
| `/health` | GET | 健康检查 |
| `/stats` | GET | 运行统计 |
| `/stats/reset` | POST | 重置统计 |
| `/docs` | GET | Swagger UI |

> 服务端只加载一个模型，`model` 字段当前不做校验，可填任意值；响应中的 `model`
> 是模型目录名（如 `qwen-1.8B`）。

### 请求参数

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `model` | string | 必需 | 模型名（不校验，见上） |
| `prompt` | string \| string[] | 必需 | 输入提示（仅 completions） |
| `max_tokens` | integer | `128` | 最大生成 token 数（1–2048） |
| `temperature` | float | `1.0` | 采样温度（0–2.0），`0` 等价贪心 |
| `top_p` | float | completions `0.95` / chat `1.0` | nucleus 采样（0–1.0） |
| `top_k` | integer | `-1` | Top-K 采样，`-1` 表示禁用 |
| `stream` | boolean | `false` | 是否 SSE 流式返回 |
| `stop` | string \| string[] | `null` | 停止字符串，可传多个 |
| `n` | integer | `1` | 生成数量（当前仅支持 1） |
| `echo` | boolean | `false` | 是否回显 prompt（仅 completions） |

**`stop` 语义**：

- 按**完整 token 序列**匹配：多 token 的停止串不会只匹配其中一部分；
- 同时命中多个时取最长匹配；
- 命中的停止文本**不会出现在输出中**（流式与非流式一致）；
- 流式路径为保证不泄漏停止文本，最多延迟 `max_stop_len` 个 token 再输出。

**`finish_reason` 取值**：与 OpenAI 规范一致，对外只返回 `stop` / `length`：

| 对外取值 | 含义 | 内部取值（仅日志/调试可见） |
|---|---|---|
| `stop` | 自然结束（EOS）、命中 `stop`，或请求被中止 | `eos` / `stop_token` / `aborted` |
| `length` | 达到 `max_tokens` 或 `max_model_len` | `max_tokens` / `length` |

### 使用 OpenAI SDK

```python
import openai

client = openai.OpenAI(base_url="http://localhost:8000/v1", api_key="dummy")  # api_key 任意

response = client.completions.create(
    model="qwen-1.8B",
    prompt="从前有座山",
    max_tokens=100,
    temperature=0.7,
)
print(response.choices[0].text)
```

### 流式输出

```python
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

```bash
# 等价 curl：SSE 格式，逐行 data: {...}，最后一行 data: [DONE]
curl -N http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen","prompt":"讲个故事","stream":true,"max_tokens":200}'
```

> 反向代理下若流式输出被攒批，需关闭响应缓冲（Nginx 示例见[部署](#-部署)）。

### 监控

```bash
curl http://localhost:8000/stats
# {"engine": {"num_waiting": 0, "num_running": 2, "num_finished": 100},
#  "service": {"total_requests": 100, "total_tokens_generated": 5000,
#              "total_time": 120.5, "avg_tokens_per_second": 41.5}}

curl -X POST http://localhost:8000/stats/reset   # 清零 service 统计
```

### 示例程序

仓库自带可运行的示例（先启动服务，再另开终端执行）：

| 文件 | 用途 |
|---|---|
| `examples/simple_client.py` | 批量补全（默认）；`python examples/simple_client.py chat` 走 chat 接口（需先恢复 chat） |
| `examples/http_client.py` | 最小 HTTP 客户端示例 |
| `examples/test_server.py` | 服务端功能自测 |
| `examples/scheduler_demo.py` | 直接使用 Engine / Scheduler 的编程示例 |
| `examples/benchmark_continuous_batching.py` | Continuous Batching 端到端基准（需真实模型） |
| `scripts/start_server.sh` | 用环境变量启动服务的 shell 封装 |
| `scripts/tp_smoke_test.py` | 张量并行手动端到端冒烟（`torchrun` 拉起） |
| `scripts/check_tp_shutdown.sh` | 验证 TP 场景下 SIGTERM 停机对齐 |

## 🔀 高级用法

### Tensor Parallelism（张量并行）

把模型按层内维度切到多张卡上，每张卡只存 `1/N` 的权重：

```bash
# 2 卡张量并行（CLI 会自动以 torchrun 自举）
minillm serve --model /path/to/qwen-1.8B --tp-size 2

# env 入口同样支持：.env.local 里写 MINILLM_TP_SIZE=2 后 python -m minillm.server

# 也可以自己用 torchrun 拉起
torchrun --nproc_per_node=2 -m minillm.cli.main serve --model /path/to/model --tp-size 2
```

- **切分方式**（Megatron 风格）：Q/K/V 按 head 切；`c_proj` / `down_proj` 行并行 +
  all-reduce；`gate` / `up_proj` 列并行；`wte` / `lm_head` 按词表切；KV cache 按 head 切；
  RMSNorm 与 RoPE 表在各 rank 复制。
- **进程模型**：每进程一张卡，只有 rank 0 提供 HTTP 服务，其余 rank 参与集合通信；
  停机时所有 rank 对齐退出。
- **限制**：当前仅 Qwen1；`vocab_size`、`num_attention_heads`、`num_key_value_heads`、
  MLP 中间维都必须能被 `tp_size` 整除（第一版不做 padding）；与 `--reload` 不兼容；
  模型前向只能由 `AsyncEngine` 的 worker 线程执行（其它线程跑前向会发起无人匹配的
  集合通信，导致所有 rank 挂死）。
- **单卡模拟**：NCCL 拒绝两个 rank 共用一张卡，验证控制流需显式指定设备并使用 gloo：

  ```bash
  minillm serve --model /path/to/model --tp-size 2 --device cuda:0 --tp-backend gloo
  ```

  这能验证控制流与数值正确性，但**不代表 NCCL 路径已在真实多卡上验证过**。

**验证工具**：

| 命令 | 作用 |
|---|---|
| `pytest tests/test_tp_equivalence.py` | TP=2 与 TP=1 的 logits / greedy 输出对比（真实模型） |
| `pytest tests/test_tp_control_flow.py` | 请求广播、abort、停机对齐（微型模型，秒级） |
| `pytest tests/distributed/` | 切分逻辑（纯 CPU，无需多进程） |
| `torchrun --nproc_per_node=2 scripts/tp_smoke_test.py --model <path> --device cuda:0 --backend gloo` | 手动端到端：参数量、all-gather、生成 |
| `scripts/check_tp_shutdown.sh <model>` | 验证向 torchrun 发 SIGTERM 后所有 rank 干净退出 |

### Triton 算子开关

- `MINILLM_USE_TRITON_OPS`：留空 / `1` / `true` 启用（默认），`0` / `false` 关闭；
- 关闭或运行在 CPU 上时，`layers/` 自动回退到 torch 参考实现；
- 两条路径应保持数值等价，`tests/test_triton_ops_integration.py` 会逐 token 校验；
- 排查数值问题时可用 `triton_ops.switch.set_triton_ops(False)` 一键回退定位。

### Python 编程接口

不经 HTTP，直接在进程内使用 `Engine`（适合脚本与实验）：

```python
import torch
from minillm import Engine, GenerationRequest, SchedulerConfig, TokenizerWrapper, load_model

model_path = "/path/to/qwen-1.8B"
model = load_model(model_path, device="cuda")
tokenizer = TokenizerWrapper(model_path)

config = SchedulerConfig(
    max_num_seqs=8,               # 批内最大序列数
    max_num_batched_tokens=2048,  # 单批 token 预算
    max_model_len=2048,
    policy="fcfs",                # 或 "priority"
)
# model_config 用于初始化 PagedAttention 的 BlockManager
engine = Engine(model, scheduler_config=config, device="cuda", model_config=model.config)

prompt = "从前有座山"
sequence = engine.generate(
    GenerationRequest(
        prompt=prompt,
        prompt_token_ids=torch.tensor(tokenizer.encode(prompt)),  # 需要 tensor，不能传 list
        max_tokens=32,
        temperature=0.7,
        stop_sequences=[[tokenizer.eos_token_id]],
    )
)
print(tokenizer.decode(sequence.generated_token_ids))
```

- `engine.generate_batch([...])` 批量生成；`engine.generate_stream(request)` 逐 token
  返回 `(token_id, logprob)`；
- 想用传统 KV cache（例如 CPU 上运行，或对照实验）：
  `SchedulerConfig(enable_paged_attention=False, ...)`；
- 多线程/线上服务请使用 `AsyncEngine`（HTTP 层走的就是它），不要在多线程里直接调用 `Engine`。

### 性能调优

| 场景 | 建议 |
|---|---|
| 吞吐优先（短请求多） | 提高 `--max-concurrent` 与 `--max-batch-tokens`（显存允许时） |
| 延迟优先（长文本） | 适当调低 `--max-concurrent` / `--max-batch-tokens`，避免长 prompt 阻塞批次 |
| 多租户 | `--scheduling-policy priority` + Python 接口里设置 `GenerationRequest.priority`（数值越小越优先） |
| 显存不足 | 降低 `--max-model-len` / `--max-concurrent` / `--max-batch-tokens`；或用 `--tp-size 2` 把权重摊到两张卡 |
| 提高并发 | 不要用多 worker！服务是单进程模型，并发由 Continuous Batching 提供（多进程会各加载一份模型） |

## 🏗️ 架构与实现

### 请求链路

```
用户请求
   ↓
FastAPI 路由 (server/routes.py)
   ↓
InferenceService (service/：参数校验、统计、SSE 封装)
   ↓
AsyncEngine (async_engine.py：请求队列 + 单后台工作线程)
   ↓
Engine (engine.py：Scheduler + ModelRunner)
   ↓
Scheduler (scheduler/) → Continuous Batching → ModelRunner (core/)
   ↓
Model (models/ + layers/) → PagedAttention (attention/)
   ↓
响应（JSON / SSE 流式）
```

### 模块结构

| 目录 | 职责 |
|---|---|
| `cli/` | 参数解析与 `serve` 入口；TP 时负责 torchrun 自举 |
| `server/` | FastAPI 路由、OpenAI 协议 schemas、SSE 响应 |
| `service/` | `InferenceService`（校验/统计/流式）与 `ModelManager`（加载与生命周期） |
| `async_engine.py` | 请求队列 + 单后台线程的统一生成循环（线程安全并发推理） |
| `engine.py` | 组合 Scheduler 与 ModelRunner，提供 `generate` / `generate_batch` / `generate_stream` |
| `core/` | `ModelRunner`：批次输入准备、前向、批量采样、KV 管理 |
| `scheduler/` | waiting/running/finished 队列、FCFS/Priority、block 分配与释放 |
| `attention/` | `BlockManager` / `BlockTable`、naive / Triton / unified paged attention |
| `distributed/` | 张量并行：切分层、集合通信、控制流 lockstep |
| `layers/` + `triton_ops/` | RMSNorm / SwiGLU / RoPE / GDN 等层，及其 Triton 实现（可回退） |
| `models/` | 模型实现（`qwen/`、`qwen3_5/`）与注册表 |
| `model_loader/` | HuggingFace 权重加载（SafeTensors / PyTorch、分片、权重映射） |
| `generation/` | `GenerationRequest` / `Sequence` / `Sampler` |
| `tokenizer/` | `TokenizerWrapper`（处理 EOS token 默认值） |

### 关键设计

- **AsyncEngine 线程模型**：HTTP 线程只负责入队；后台单线程串行执行调度 + 前向 + 采样，
  非流式请求通过 `Future` 回传结果，流式请求通过 `Queue` 逐 token 推送。
- **Continuous Batching**：每个 forward step 后检查完成序列并立即释放资源，新请求可随时
  加入当前批次；`max_num_seqs` 与 `max_num_batched_tokens` 共同约束批次大小。
- **Paged KV Cache**：KV 按 block（默认 16 token）分配，`BlockManager` 维护物理 block 池，
  `BlockTable` 记录逻辑到物理的映射；prefill 写入初始 KV，decode 复用并追加。
- **精度**：`load_model(dtype=None)` 跟随 config 的 `torch_dtype`（Qwen1 / Qwen3.5 为
  fp16）；KV cache dtype 跟随模型实际 dtype；RoPE 的 `inv_freq` 与 cos/sin 表保持 fp32；
  采样前 logits 统一升到 fp32，避免 fp16 下 softmax 精度不足。
- **模型能力降级**：模型可通过 `supports_paged_attention = False` 声明不支持分页
  （Qwen3.5 的 GDN 层持有 recurrent state），`Engine` 会自动切回传统 KV cache。

## 📈 性能基准

仓库提供两个可复现的基准脚本；下面的实测数据全部来自这些脚本（附硬件与参数），不做无来源的宣称：

| 脚本 | 测什么 | 依赖 |
|---|---|---|
| `python examples/benchmark_continuous_batching.py` | 端到端吞吐/延迟：Continuous Batching 对比逐请求串行 | 真实模型 + GPU |
| `python benchmarks/benchmark_unified_attention.py` | attention 内核微基准：unified Triton 对比 naive 实现 | CUDA（不需要模型权重） |

建议关注的指标：输出吞吐（tokens/s）、首 token 延迟（TTFT）、平均逐 token 延迟。
对比不同配置时固定模型、prompt 集与 `max_tokens`，并至少重复 3 次取中位数。

**本机实测（内核级微基准，仅供参考量级）**：RTX 4060 Ti 16 GB、fp16、
`benchmarks/benchmark_unified_attention.py`，naive 实现对比 unified Triton，
decode 100 次 / prefill 50 次迭代取平均：

| 场景 | Naive | Unified Triton | 提速 |
|---|---|---|---|
| Decode（batch=4, seq=128） | 2.20 ms | 0.58 ms | 3.8× |
| Decode（batch=16, seq=128） | 10.17 ms | 1.60 ms | 6.3× |
| Decode（batch=4, seq=512） | 5.30 ms | 0.74 ms | 7.1× |
| Prefill（batch=1, seq=128） | 8.17 ms | 0.27 ms | 30× |
| Prefill（batch=4, seq=512） | 160.03 ms | 1.27 ms | 126× |

以上为单机单次运行结果，仅反映内核层面的量级差异；端到端吞吐/延迟请用
`examples/benchmark_continuous_batching.py` 在自己的硬件上测量。

## 🛠️ 开发

### 测试

```bash
pytest -m "not slow"                  # 快速测试（不加载真实模型）
pytest tests/                         # 全量测试（需要数 GB 内存/显存）
pytest tests/test_scheduler.py -q     # 指定文件
pytest tests/attention/               # PagedAttention / Triton 相关
pytest --cov=minillm                  # 覆盖率
```

测试标记：`slow`（加载真实模型）、`integration`、`semantic`、`comparison`。
**慢速测试不要并行**（`-n auto` 会同时加载多份模型导致 OOM）；快速测试可安全并行。

### 代码质量

```bash
ruff check . && ruff format .
mypy .
pre-commit run --all-files     # 提交前必跑
```

开发约定（目录组织、模型注册步骤、张量并行注意事项等）见 [`CLAUDE.md`](CLAUDE.md)
与 [`AGENTS.md`](AGENTS.md)。

## 📦 部署

> ⚠️ **Docker / Docker Compose 部署当前未维护、暂不可用**：基础镜像与构建流程近期有
> 改动，但未完成完整的构建验证（需外网拉取基础镜像）。请优先使用源码启动
> （见[快速开始](#-快速开始)）或下方的 systemd 方式，Docker 命令仅供参考。

### Docker

```bash
docker build -t minillm:latest .

# CPU（仅用于功能验证；PagedAttention 需要 CUDA）
docker run -d --name minillm -p 8000:8000 \
  -v /path/to/model:/models minillm:latest \
  --model /models/qwen-1.8B --device cpu

# GPU（需要 nvidia-container-toolkit）
docker run -d --name minillm --gpus all -p 8000:8000 \
  -v /path/to/model:/models minillm:latest \
  --model /models/qwen-1.8B --device cuda
```

镜像基于 Ubuntu 24.04 + Python 3.12，内置 `HEALTHCHECK`（`curl /health`）；
模型权重在运行时挂载，不打进镜像。

### Docker Compose

```bash
# 先修改 docker-compose.yml 中的模型挂载路径与 --model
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

        # 关键：SSE 流式必须关闭响应缓冲，否则输出会被攒到最后一次性返回
        proxy_buffering off;
        proxy_cache off;

        proxy_read_timeout 300s;
        proxy_send_timeout 300s;
    }
}
```

## ❓ 常见问题

**能不用 GPU 吗？**
模型加载与 torch 参考路径可以跑在 CPU 上，但 PagedAttention 与 Triton 算子需要 CUDA。
CPU 场景请走 Python 接口并设置 `SchedulerConfig(enable_paged_attention=False)`；
HTTP 服务当前没有暴露该开关，CPU 上运行 HTTP 服务不在支持范围。

**显存不够怎么办？**
依次尝试：减小 `--max-model-len` → 减小 `--max-concurrent` / `--max-batch-tokens` →
用 `--tp-size 2` 把权重分到两张卡 → 换更小的模型。

**为什么 chat 接口返回 501？**
`/v1/chat/completions` 存在已知问题，已整体下线（含流式），由
`minillm/server/routes.py` 的 `ENABLE_CHAT_API` 控制；修复前请使用 `/v1/completions`。

**请求里的 `model` 字段要填什么？**
当前不校验（单模型服务），填任意值均可；响应中的 `model` 是模型目录名。

**流式输出被"攒"到最后才返回？**
反向代理（Nginx 等）开了响应缓冲，设置 `proxy_buffering off`。

**张量并行启动报错或卡死？**
先按上文用 `--device cuda:0 --tp-backend gloo` 做单卡控制流验证（NCCL 不允许两个 rank
共用一张卡）；确认 `--tp-size` 的整除约束；确认没有和 `--reload` 同时使用。

**`unrecognized arguments: --verbose`？**
`-v` / `--verbose` 是顶层参数，写成 `minillm -v serve ...`。

## ⚠️ 已知限制

- `/v1/chat/completions` 停用（见常见问题）；
- Docker 部署未维护、暂不可用（见[部署](#-部署)）；
- 服务端只加载一个模型，且**没有任何鉴权**——请勿直接暴露到公网，需自行在反代层加认证；
- 张量并行仅支持 Qwen1，且 NCCL 路径尚未在真实多卡环境验证（gloo 单卡模拟已验证控制流）；
- Qwen3.5 不支持 PagedAttention（GDN 层带 recurrent state），走传统 KV cache；
- Llama 等其他架构未实现；`n` 参数仅支持 1；无 chunked prefill / prefix caching。

## 🗺️ 路线图

- 修复并重新开放 Chat Completions 接口；
- 认证中间件与请求限流；
- 多模型管理与热加载；
- Chunked Prefill（降低长 prompt 首 token 延迟）、Prefix Caching（公共前缀复用）；
- 模型量化、FlashAttention 后端、投机采样。

## 🤝 贡献

欢迎提交 Issue 与 Pull Request：

1. 从 `main` 切出功能分支，保持提交聚焦；
2. 提交信息用命令式前缀（`feat:` / `fix:` / `perf:` / `chore:` / `refactor:` / `docs:`）；
3. 行为变更请附带或更新对应测试（快速子集必须通过，慢速测试按需运行）；
4. 提交前运行 `pre-commit run --all-files`。

## 📄 许可证

本项目采用 [MIT License](LICENSE)，Copyright (c) 2026 ker-zhao。
详见仓库根目录的 [`LICENSE`](LICENSE) 文件。
