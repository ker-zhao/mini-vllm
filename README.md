# Mini Inference Engine - Model Loader

Week 9 的 Model Manager/Loader 实现，用于加载和管理 HuggingFace 格式的大语言模型。

**Week 10 更新**: 新增 Request & Sequence 抽象以及基础生成逻辑。

## 功能特性

### 模型加载 (Week 9)
- ✅ 支持 SafeTensors 和 PyTorch 格式的权重文件
- ✅ 流式加载权重（迭代器模式）
- ✅ 模型注册表机制（装饰器注册）
- ✅ 支持分片模型（自动处理 index.json）
- ✅ 灵活的权重名称映射
- ✅ 完整的错误处理和验证
- ✅ 预留分布式训练接口（tp_rank, tp_size）

### 文本生成 (Week 10)
- ✅ Request 和 Sequence 数据抽象
- ✅ 多种采样策略（Greedy, Temperature, Top-K, Top-P）
- ✅ 自回归生成循环
- ✅ Tokenizer 集成
- ✅ 支持停止条件（max_tokens, stop_token）
- ✅ Log 概率记录
- ✅ 批量生成支持（当前为串行）

## 已支持的模型

- **QWenLMHeadModel** - Qwen1 系列模型
- **Qwen2ForCausalLM** - Qwen2 系列模型（待测试）
- **LlamaForCausalLM** - Llama 系列模型（待测试）

## 快速开始

### 安装依赖

```bash
# 安装基础依赖
uv pip install torch safetensors tqdm transformers tiktoken

# 安装开发依赖（可选）
uv pip install -e ".[dev]"
```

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
├── config/
│   └── model_config.py          # 模型配置类
├── model_loader/
│   ├── __init__.py              # 公共接口
│   ├── base_loader.py           # 加载器基类
│   ├── default_loader.py        # 默认加载器实现
│   ├── weight_utils.py          # 权重加载工具
│   └── exceptions.py            # 自定义异常
├── models/
│   ├── __init__.py              # 模型注册表
│   ├── base_model.py            # 模型基类
│   ├── llama.py                 # Llama 模型实现
│   ├── qwen.py                  # Qwen1 模型实现
│   └── qwen2.py                 # Qwen2 模型实现
├── generation/                  # 新增 (Week 10)
│   ├── __init__.py
│   ├── request.py               # GenerationRequest
│   ├── sequence.py              # Sequence
│   ├── sampler.py               # 采样策略
│   └── generator.py             # 生成器
├── tokenizer/                   # 新增 (Week 10)
│   ├── __init__.py
│   └── tokenizer_wrapper.py     # Tokenizer 包装器
├── utils/
│   ├── logger.py                # 日志工具
│   └── path_utils.py            # 路径处理工具
└── tests/
    ├── test_end_to_end.py       # 端到端测试
    ├── test_qwen_forward.py     # Qwen forward 测试
    └── test_generation.py       # 生成逻辑测试 (Week 10)
```

## 设计亮点

### 1. 流式加载

使用迭代器模式，避免一次性加载所有权重到内存：

```python
for name, tensor in safetensors_weights_iterator(files):
    param.data.copy_(tensor)
```

### 2. 模型注册表

使用装饰器注册模型类，易于扩展：

```python
@register_model("LlamaForCausalLM")
class LlamaForCausalLM(BaseModel): ...
```

### 3. 权重名称映射

在模型类中处理 HuggingFace 权重名到内部参数名的映射：

```python
def _map_weight_name(self, hf_name: str) -> str:
    # 自定义映射逻辑
    return our_name
```

### 4. SafeTensors 优先

优先使用 SafeTensors 格式（更安全、更快），自动回退到 PyTorch 格式。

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
