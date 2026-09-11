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

```bash
# 基本启动
minillm serve --model /path/to/model

# 完整参数示例
minillm serve \
    --model /path/to/qwen-1.8B \
    --host 0.0.0.0 \
    --port 8000 \
    --device cuda \
    --max-concurrent 8
```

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
├── generation/           # 文本生成逻辑
├── models/               # 模型实现 (Qwen, Llama)
├── model_loader/         # 模型加载器
└── engine.py             # 推理引擎入口
```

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

- `POST /v1/chat/completions` - Chat API（OpenAI 兼容）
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
- Docker 部署支持

### 🚧 计划中

- 认证中间件
- 多模型管理和热加载
- WebSocket 支持
- Tensor Parallelism（多 GPU 支持）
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
