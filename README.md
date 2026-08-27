# Mini Inference Engine - Model Loader

Week 9 的 Model Manager/Loader 实现，用于加载和管理 HuggingFace 格式的大语言模型。

## 功能特性

- ✅ 支持 SafeTensors 和 PyTorch 格式的权重文件
- ✅ 流式加载权重（迭代器模式）
- ✅ 模型注册表机制（装饰器注册）
- ✅ 支持分片模型（自动处理 index.json）
- ✅ 灵活的权重名称映射
- ✅ 完整的错误处理和验证
- ✅ 预留分布式训练接口（tp_rank, tp_size）

## 已支持的模型

- **LlamaForCausalLM** - Llama 系列模型
- **QWenLMHeadModel** - Qwen 系列模型

## 快速开始

### 安装依赖

```bash
# 安装基础依赖
uv pip install torch safetensors tqdm

# 安装开发依赖（可选）
uv pip install -e ".[dev]"
```

### 基本使用

```python
from mini_inference_engine.model_loader import load_model

# 加载模型
model = load_model(
    model_path="/path/to/model",
    device="cuda",  # 或 "cpu"
)

# 模型已加载，可以进行推理
print(f"模型参数量: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")
```

### 高级使用

```python
from mini_inference_engine.model_loader import get_model_loader

# 获取加载器实例
loader = get_model_loader(
    loader_type="default",
    tp_rank=0,  # Tensor Parallelism rank (Week 13)
    tp_size=1,  # Tensor Parallelism size (Week 13)
)

# 加载模型
model = loader.load_model(model_path="/path/to/model", device="cuda", dtype=torch.float16)
```

## 项目结构

```
mini_inference_engine/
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
│   └── qwen.py                  # Qwen 模型实现
├── utils/
│   ├── logger.py                # 日志工具
│   └── path_utils.py            # 路径处理工具
└── tests/
    └── test_end_to_end.py       # 端到端测试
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

运行端到端测试：

```bash
python mini_inference_engine/tests/test_end_to_end.py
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
- ⏸️ 未实现：forward 完整实现（Day 2）
- ⏸️ 未实现：HF Hub 自动下载（需手动下载）
- ⏸️ 未实现：QKV 融合优化（Week 11）
- ⏸️ 未实现：完整的分布式支持（Week 13）

## 下一步计划

### Day 2（完善）
- [ ] 添加更多单元测试
- [ ] 完善错误处理
- [ ] 性能优化
- [ ] 文档补充

### Week 10-11（推理引擎）
- [ ] 实现基础的 forward 逻辑
- [ ] 添加 Tokenizer 集成
- [ ] 实现简单的生成逻辑

### Week 13（分布式）
- [ ] 实现 Tensor Parallelism
- [ ] 支持多 GPU 推理

## 参考文档

- [model_manager_implementation_plan.md](../week9/model_manager_implementation_plan.md) - 详细实施计划
- [model_loader_design.md](../week9/model_loader_design.md) - 架构设计
- [model_loader_technical_decisions.md](../week9/model_loader_technical_decisions.md) - 技术决策

## License

本项目仅用于学习目的。
