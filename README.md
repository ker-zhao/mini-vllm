# miniLLM - 高性能推理引擎

一个轻量级、高性能的大语言模型推理引擎，支持 Continuous Batching 和 OpenAI 兼容 API。

**最新更新**: 新增 HTTP API 服务和命令行工具。

## 功能特性

### 核心推理引擎
- ✅ **Continuous Batching** - 动态批处理，自动管理请求队列
- ✅ **PagedAttention** - 高效的 KV Cache 管理
- ✅ **多种采样策略** - Greedy, Temperature, Top-K, Top-P
- ✅ **流式生成** - 支持 Server-Sent Events (SSE)
- ✅ **调度策略** - FCFS 和优先级调度

### HTTP API 服务
- ✅ **OpenAI 兼容 API** - 可直接替换 OpenAI SDK
- ✅ **Chat Completions API** - `/v1/chat/completions`
- ✅ **Completions API** - `/v1/completions`
- ✅ **流式输出** - 支持 SSE 流式响应
- ✅ **自动 API 文档** - Swagger UI

### 模型支持
- ✅ **SafeTensors** 和 PyTorch 格式
- ✅ **流式加载** - 避免内存峰值
- ✅ **分片模型** - 自动处理大模型
- ✅ **灵活映射** - 自动权重名称转换

## 已支持的模型

- **QWenLMHeadModel** - Qwen1 系列模型
- **Qwen2ForCausalLM** - Qwen2 系列模型（待测试）
- **LlamaForCausalLM** - Llama 系列模型（待测试）

## 快速开始

### 安装

```bash
# 克隆项目
git clone https://github.com/yourusername/miniLLM.git
cd miniLLM

# 安装基础依赖
pip install -e .

# 安装服务器依赖
pip install -e ".[server]"

# 安装开发依赖（可选）
pip install -e ".[dev]"
```

### 启动 HTTP 服务

```bash
# 基本启动
minillm serve --model /path/to/model

# 完整参数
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
    messages=[{"role": "user", "content": "Write a story"}],
    stream=True
)

for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

更多示例请查看 [API 使用指南](docs/API_GUIDE.md)。

### 基本使用 - 模型加载

```python
from minillm import load_model

# 加载模型
model = load_model(
    model_path="/path/to/model",
    device="cuda",  # 或 "cpu"
)

# 模型已加载，可以进行推理
print(f"模型参数量: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")
```

### 基本使用 - 文本生成

```python
import torch
from minillm import load_model
from minillm.generation import Generator, GenerationRequest
from minillm.tokenizer import TokenizerWrapper

# 加载模型和 tokenizer
model = load_model(model_path="/path/to/model", device="cpu")
model.eval()

tokenizer = TokenizerWrapper(model_path="/path/to/model")
generator = Generator(model, device="cpu")

# 创建生成请求
prompt = "Hello, world!"
prompt_ids = torch.tensor(tokenizer.encode(prompt))

request = GenerationRequest(
    prompt=prompt,
    prompt_token_ids=prompt_ids,
    max_tokens=50,
    temperature=0.7,
    top_p=0.9,
)

# 生成文本
sequence = generator.generate(request, verbose=True)
generated_text = tokenizer.decode(sequence.generated_token_ids)

print(f"Generated: {generated_text}")
```

### 采样策略示例

```python
# 贪婪采样（确定性）
request = GenerationRequest(
    prompt=prompt,
    prompt_token_ids=prompt_ids,
    max_tokens=50,
    temperature=0.0,  # 贪婪
)

# Temperature 采样
request = GenerationRequest(
    prompt=prompt,
    prompt_token_ids=prompt_ids,
    max_tokens=50,
    temperature=0.8,
)

# Top-K 采样
request = GenerationRequest(
    prompt=prompt,
    prompt_token_ids=prompt_ids,
    max_tokens=50,
    temperature=0.8,
    top_k=50,
)

# Top-P (Nucleus) 采样
request = GenerationRequest(
    prompt=prompt,
    prompt_token_ids=prompt_ids,
    max_tokens=50,
    temperature=0.8,
    top_p=0.95,
)
```

## 项目结构

```
minillm/
├── cli/                        # 命令行工具
│   ├── main.py                # CLI 入口
│   └── serve.py               # 服务启动命令
├── server/                     # HTTP 服务
│   ├── app.py                 # FastAPI 应用
│   ├── routes.py              # API 路由
│   └── schemas.py             # Pydantic 模型
├── service/                    # 服务层
│   ├── model_manager.py       # 模型管理器
│   └── inference_service.py   # 推理服务封装
├── core/                       # 核心引擎
│   └── model_runner.py        # 模型执行器
├── scheduler/                  # 调度器
│   ├── scheduler.py           # 调度器实现
│   └── policy.py              # 调度策略
├── attention/                  # 注意力机制
│   ├── paged_attention.py     # PagedAttention
│   └── triton_*.py            # Triton 优化内核
├── generation/                 # 生成逻辑
│   ├── request.py             # 请求抽象
│   ├── sequence.py            # 序列抽象
│   └── sampler.py             # 采样器
├── models/                     # 模型实现
│   ├── qwen.py                # Qwen 模型
│   ├── qwen2.py               # Qwen2 模型
│   └── llama.py               # Llama 模型
├── model_loader/               # 模型加载
│   └── default_loader.py      # 加载器实现
└── engine.py                   # 推理引擎
```

## 设计亮点

### 1. Continuous Batching

动态批处理技术，自动管理请求队列：
- 短请求完成后立即释放资源
- 新请求可以立即加入批次
- 最大化 GPU 利用率

### 2. PagedAttention

高效的 KV Cache 管理：
- 分页存储，避免内存碎片
- 支持动态增长
- Triton 优化的高性能内核

### 3. OpenAI 兼容 API

完全兼容 OpenAI API 格式：
- 可直接替换 OpenAI SDK 的 base_url
- 支持现有工具和框架集成
- 标准化的请求和响应格式

### 4. 灵活的调度策略

支持多种调度策略：
- **FCFS** (先来先服务) - 公平调度
- **Priority** (优先级) - 支持请求优先级

## 测试

运行所有测试：

```bash
# 运行所有测试
pytest tests/ -v

# 只运行快速测试（跳过模型加载）
pytest tests/ -m "not slow" -v

# 运行生成逻辑测试
pytest tests/test_generation.py -v

# 运行特定测试
pytest tests/test_generation.py::test_greedy_generation -v -s
```

预期输出：
```
============================================================
✅ 所有测试通过！
============================================================
```

## 代码质量检查

项目配置了 Ruff 和 mypy 进行代码检查：

```bash
# 运行 linter 检查
ruff check .

# 自动修复问题
ruff check . --fix

# 格式化代码
ruff format .

# 类型检查
mypy .

# 运行所有检查（pre-commit）
pre-commit run --all-files
```

Git commit 时会自动运行这些检查。

## 性能

在 Qwen-1.8B 模型上的测试结果：

- **参数量**: 1.84B
- **加载时间**: ~8秒（CPU，SafeTensors）
- **内存占用**: ~7GB（float32）

## Week 9 简化说明

本实现是 Week 9 的简化版本，专注于核心功能：

- ✅ 已实现：模型加载、权重管理、基础架构
- ✅ 已实现：Qwen1 完整 forward 实现 (Week 9)
- ✅ 已实现：Request/Sequence 抽象、采样策略、生成逻辑 (Week 10)
- ⏸️ 未实现：KV Cache 优化（Week 11）
- ⏸️ 未实现：真正的批量并行处理（Week 11）
- ⏸️ 未实现：Continuous Batching（Week 11）
- ⏸️ 未实现：HF Hub 自动下载（需手动下载）
- ⏸️ 未实现：完整的分布式支持（Week 13）

## 下一步计划

### Week 11（推理优化）
- [ ] 实现 KV Cache（5-10x 速度提升）
- [ ] 真正的批量并行处理
- [ ] Continuous Batching
- [ ] Flash Attention 集成

### Week 13（分布式）
- [ ] 实现 Tensor Parallelism
- [ ] 支持多 GPU 推理

## 参考文档

- [model_manager_implementation_plan.md](../week9/model_manager_implementation_plan.md) - 详细实施计划
- [model_loader_design.md](../week9/model_loader_design.md) - 架构设计
- [model_loader_technical_decisions.md](../week9/model_loader_technical_decisions.md) - 技术决策

## License

本项目仅用于学习目的。
