# miniLLM

一个轻量级、高性能的大语言模型推理引擎，提供 OpenAI 兼容的 API 接口。

## ✨ 核心特性

- **🚀 Continuous Batching** - 动态批处理，自动管理请求队列，最大化 GPU 利用率
- **💾 PagedAttention** - 高效的 KV Cache 管理，支持 Triton 优化内核
- **🔌 OpenAI 兼容 API** - 完全兼容 OpenAI SDK，可直接替换 base_url
- **📡 流式输出** - 支持 Server-Sent Events (SSE) 实时响应
- **🛠️ 命令行工具** - 一行命令启动推理服务
- **🐳 Docker 支持** - 开箱即用的容器化部署

## 🚀 快速开始

### 安装

```bash
# 克隆项目
git clone https://github.com/yourusername/miniLLM.git
cd miniLLM

# 安装核心依赖
pip install -e .

# 安装服务器组件（可选）
pip install -e ".[server]"
```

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
    --max-concurrent 8

# 方式二：环境变量（适合 IDE 断点调试，参数写在 .env.local 里）
cp .env.example .env.local   # 填写 MINILLM_MODEL_PATH
python -m minillm.server
```

`.env.local` 由 IDE（`.vscode/launch.json` 的 `envFile`）自动注入；在终端里直接运行
方式二需要先手动注入：

```bash
set -a; source .env.local; set +a
python -m minillm.server
```

两种方式支持同一组开关，对应关系是 `--tp-size` ↔ `MINILLM_TP_SIZE`、
`--max-batch-tokens` ↔ `MINILLM_MAX_BATCH_TOKENS`、`--disable-cors` ↔
`MINILLM_DISABLE_CORS`，完整清单见 `.env.example` 与 `minillm/launcher.py`。

### 使用 API

```python
import openai

# 配置客户端
client = openai.OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="dummy"
)

# Chat Completion
response = client.chat.completions.create(
    model="qwen",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello!"}
    ],
    max_tokens=100,
    temperature=0.7
)

print(response.choices[0].message.content)

# 流式输出
stream = client.chat.completions.create(
    model="qwen",
    messages=[{"role": "user", "content": "讲个故事"}],
    stream=True
)

for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

**更多示例**: 查看 [快速开始指南](docs/QUICKSTART.md) 和 [API 使用指南](docs/API_GUIDE.md)

## 📋 支持的模型

- **Qwen 系列** - Qwen1, Qwen2 (已测试 Qwen-1.8B)
- **Llama 系列** - Llama, Llama2, Llama3 (待测试)
- 支持 SafeTensors 和 PyTorch 格式
- 自动处理模型分片和权重映射

## 🏗️ 架构概览

```
用户请求
    ↓
FastAPI HTTP 服务
    ↓
InferenceService (参数验证、统计)
    ↓
Engine (调度器 + 执行器)
    ↓
ModelRunner (Continuous Batching)
    ↓
Model (PagedAttention)
    ↓
响应 (JSON/SSE 流式)
```

**项目结构**:
```
minillm/
├── cli/                  # 命令行工具
├── server/               # HTTP API 服务
├── service/              # 服务层封装
├── core/                 # 核心推理引擎
├── scheduler/            # 请求调度器
├── attention/            # PagedAttention 实现
├── distributed/          # 张量并行（切分层、集合通信、控制流）
├── generation/           # 文本生成逻辑
├── models/               # 模型实现 (Qwen, Llama)
├── model_loader/         # 模型加载器
└── engine.py             # 推理引擎入口
```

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

## 📚 文档

- **[快速开始指南](docs/QUICKSTART.md)** - 5 分钟上手
- **[API 使用指南](docs/API_GUIDE.md)** - 完整的 API 文档和示例
- **[部署指南](docs/DEPLOYMENT.md)** - 生产环境部署最佳实践
- **[实现总结](docs/IMPLEMENTATION_SUMMARY.md)** - 技术架构和实现细节

## 🎯 性能特性

### Continuous Batching

动态批处理技术，实现高效的请求管理：
- 短请求完成后立即释放资源
- 新请求可以立即加入当前批次
- 自动平衡吞吐量和延迟

### PagedAttention

分页式 KV Cache 管理：
- 避免内存碎片和预分配浪费
- 支持动态序列长度
- Triton 优化的高性能内核

## 🌐 API 端点

- `POST /v1/chat/completions` - Chat API（OpenAI 兼容，**当前停用**：返回 501，待修复后开放）
- `POST /v1/completions` - 文本补全 API
- `GET /v1/models` - 获取可用模型列表
- `GET /health` - 健康检查
- `GET /stats` - 服务统计信息
- `GET /docs` - Swagger API 文档

## 🧪 测试

```bash
# 运行所有测试
pytest tests/ -v

# 只运行快速测试（跳过模型加载）
pytest tests/ -m "not slow" -v

# 代码质量检查
ruff check .
ruff format .
mypy .

# 运行 pre-commit 检查
pre-commit run --all-files
```

## 📦 部署

### Docker 部署

```bash
# 构建镜像
docker build -t minillm:latest .

# 运行容器
docker run -p 8000:8000 \
    -v /path/to/models:/models \
    minillm:latest \
    --model /models/qwen-1.8B
```

### Docker Compose

```bash
docker-compose up -d
```

详细的部署说明请参考 [部署指南](docs/DEPLOYMENT.md)。

## 📊 项目状态

### ✅ 已完成

- HTTP API 服务（OpenAI 兼容）
- 命令行工具
- Continuous Batching
- PagedAttention
- 流式输出（SSE）
- 多种采样策略（Greedy, Temperature, Top-K, Top-P）
- 调度策略（FCFS, Priority）
- Tensor Parallelism（多 GPU 支持，当前支持 Qwen1）
- Docker 部署支持

### 🚧 计划中

- 认证中间件
- 多模型管理和热加载
- WebSocket 支持
- 模型量化集成
- Flash Attention 优化

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📄 许可证

本项目仅用于学习和研究目的。

---

**快速链接**:
- 📖 [快速开始](docs/QUICKSTART.md)
- 🔌 [API 文档](docs/API_GUIDE.md)
- 🚀 [部署指南](docs/DEPLOYMENT.md)
- 💡 [技术细节](docs/IMPLEMENTATION_SUMMARY.md)
