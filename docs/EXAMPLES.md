# 使用示例

本文档提供 Mini Inference Engine Model Loader 的详细使用示例。

## 目录

1. [基础使用](#基础使用)
2. [高级配置](#高级配置)
3. [支持的模型](#支持的模型)
4. [常见问题](#常见问题)
5. [性能优化建议](#性能优化建议)

---

## 基础使用

### 示例1: 加载本地模型（最简单）

```python
from mini_inference_engine.model_loader import load_model

# 加载模型
model = load_model(
    model_path="/home/ker/.cache/huggingface/hub/models--Qwen--Qwen-1_8B/snapshots/xxx",
    device="cuda"
)

# 查看模型信息
print(f"模型类型: {type(model).__name__}")
print(f"参数量: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")
```

### 示例2: 在CPU上加载

```python
from mini_inference_engine.model_loader import load_model

# 在CPU上加载（适合调试）
model = load_model(
    model_path="/path/to/model",
    device="cpu"
)

print("模型已在CPU上加载完成")
```

### 示例3: 查看支持的模型架构

```python
from mini_inference_engine.models import list_supported_architectures

# 列出所有支持的架构
architectures = list_supported_architectures()
print(f"支持的架构: {architectures}")
# 输出: ['LlamaForCausalLM', 'QWenLMHeadModel']
```

---

## 高级配置

### 示例4: 使用加载器实例

```python
from mini_inference_engine.model_loader import get_model_loader
import torch

# 获取加载器
loader = get_model_loader(
    loader_type="default",
    tp_rank=0,      # Tensor Parallelism rank (未来功能)
    tp_size=1       # Tensor Parallelism size (未来功能)
)

# 加载模型并指定数据类型
model = loader.load_model(
    model_path="/path/to/model",
    device="cuda",
    dtype=torch.float16  # 使用半精度
)
```

### 示例5: 加载配置信息

```python
from mini_inference_engine.config.model_config import ModelConfig

# 只加载配置，不加载模型
config = ModelConfig.from_pretrained("/path/to/model")

print(f"架构: {config.architecture}")
print(f"隐藏层维度: {config.hidden_size}")
print(f"层数: {config.num_hidden_layers}")
print(f"注意力头数: {config.num_attention_heads}")
print(f"词表大小: {config.vocab_size}")
```

### 示例6: 自定义日志级别

```python
from mini_inference_engine.utils.logger import init_logger
import logging

# 获取logger并设置为DEBUG级别
logger = init_logger("mini_inference_engine")
logger.setLevel(logging.DEBUG)

# 现在会看到更详细的日志
from mini_inference_engine.model_loader import load_model
model = load_model("/path/to/model", device="cpu")
```

---

## 支持的模型

### Qwen-1.8B

```python
from mini_inference_engine.model_loader import load_model

# Qwen模型路径
model_path = "/home/ker/.cache/huggingface/hub/models--Qwen--Qwen-1_8B/snapshots/fa6e214ccbbc6a55235c26ef406355b6bfdf5eed"

# 加载
model = load_model(model_path, device="cuda")

# 模型信息
print(f"架构: QWenLMHeadModel")
print(f"参数量: 1.84B")
print(f"隐藏层: 2048")
print(f"层数: 24")
```

### Llama系列

```python
from mini_inference_engine.model_loader import load_model

# Llama模型路径（示例）
model_path = "/path/to/llama-7b"

# 加载
model = load_model(model_path, device="cuda")

print(f"架构: LlamaForCausalLM")
```

---

## 常见问题

### Q1: 如何下载模型？

**A**: Week 9版本不支持自动下载，需要手动下载：

```python
# 方法1: 使用transformers
from transformers import AutoModel
AutoModel.from_pretrained("Qwen/Qwen-1_8B")

# 方法2: 使用huggingface_hub
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen-1_8B")
```

下载后的模型通常在 `~/.cache/huggingface/hub/` 目录下。

### Q2: 如何查看模型的权重文件？

```python
from mini_inference_engine.model_loader.weight_utils import find_weight_files

model_path = "/path/to/model"
files, format_type = find_weight_files(model_path)

print(f"格式: {format_type}")
print(f"文件数量: {len(files)}")
for f in files:
    print(f"  - {f}")
```

### Q3: 如何验证模型是否正确加载？

```python
from mini_inference_engine.model_loader import load_model

model = load_model("/path/to/model", device="cpu")

# 检查1: 参数数量
total_params = sum(p.numel() for p in model.parameters())
print(f"总参数量: {total_params:,}")

# 检查2: 权重不是零
for name, param in model.named_parameters():
    if param.sum() == 0:
        print(f"警告: {name} 的权重为零")
    else:
        print(f"✅ {name}: 权重正常")
    break  # 只检查第一个

# 检查3: 模型可以移动到GPU
if torch.cuda.is_available():
    model = model.to("cuda")
    print("✅ 模型成功移动到GPU")
```

### Q4: 遇到 "Missing config.json" 错误怎么办？

**A**: 确保模型目录包含完整的文件：

```bash
ls /path/to/model/
# 应该包含:
# - config.json
# - *.safetensors 或 *.bin
# - (可选) model.safetensors.index.json
```

### Q5: SafeTensors vs PyTorch格式，哪个更好？

**A**: SafeTensors更好：
- 加载速度更快（~2-3倍）
- 更安全（不执行任意代码）
- 内存占用更小

Loader会自动优先使用SafeTensors，如果不存在则回退到PyTorch格式。

---

## 性能优化建议

### 优化1: 使用半精度

```python
import torch
from mini_inference_engine.model_loader import load_model

# 使用float16减少内存占用
model = load_model(
    "/path/to/model",
    device="cuda",
    dtype=torch.float16  # 或 torch.bfloat16
)

# 内存节省: ~50%
# 速度提升: ~1.5-2x
```

### 优化2: 预加载到GPU

```python
# 直接加载到GPU，避免CPU->GPU的数据传输
model = load_model("/path/to/model", device="cuda")
```

### 优化3: 检查权重格式

```python
from mini_inference_engine.model_loader.weight_utils import find_weight_files

files, format_type = find_weight_files("/path/to/model")

if format_type == "pytorch":
    print("建议：转换为SafeTensors格式以获得更好的性能")
    print("参考: https://github.com/huggingface/safetensors")
```

### 优化4: 批量加载多个模型

```python
from mini_inference_engine.model_loader import get_model_loader

# 复用loader实例
loader = get_model_loader("default")

models = []
for model_path in ["/path/to/model1", "/path/to/model2"]:
    model = loader.load_model(model_path, device="cuda")
    models.append(model)
```

---

## 完整示例：端到端流程

```python
#!/usr/bin/env python3
"""
完整示例：加载模型并进行基础验证
"""
import torch
from mini_inference_engine.model_loader import load_model
from mini_inference_engine.config.model_config import ModelConfig

def main():
    # 配置
    model_path = "/path/to/your/model"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 60)
    print("Mini Inference Engine - 完整示例")
    print("=" * 60)

    # 步骤1: 加载配置
    print("\n步骤1: 加载配置...")
    config = ModelConfig.from_pretrained(model_path)
    print(f"  架构: {config.architecture}")
    print(f"  层数: {config.num_hidden_layers}")
    print(f"  隐藏层维度: {config.hidden_size}")

    # 步骤2: 加载模型
    print(f"\n步骤2: 加载模型到 {device}...")
    model = load_model(model_path, device=device)
    print(f"  模型类型: {type(model).__name__}")

    # 步骤3: 验证参数
    print("\n步骤3: 验证参数...")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  总参数量: {total_params:,} ({total_params/1e9:.2f}B)")

    # 步骤4: 检查权重
    print("\n步骤4: 检查权重...")
    for name, param in list(model.named_parameters())[:3]:
        weight_sum = param.sum().item()
        print(f"  {name}: sum={weight_sum:.4f}")

    # 步骤5: 设置为评估模式
    print("\n步骤5: 设置为评估模式...")
    model.eval()
    print("  ✅ 模型已准备就绪")

    print("\n" + "=" * 60)
    print("✅ 所有步骤完成！")
    print("=" * 60)

if __name__ == "__main__":
    main()
```

---

## 下一步

查看更多文档：
- [README.md](README.md) - 项目概览
- [IMPLEMENTATION_PROGRESS.md](IMPLEMENTATION_PROGRESS.md) - 实施进度
- [../week9/model_manager_implementation_plan.md](../week9/model_manager_implementation_plan.md) - 详细设计
