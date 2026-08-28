# 测试指南

本项目使用 pytest 作为测试框架。

## 安装测试依赖

```bash
uv pip install -e ".[test]"
```

## 常用命令

### 运行快速测试（推荐）
```bash
# 跳过需要加载大模型的慢速测试，避免 OOM
pytest -m "not slow"
```

### 运行所有测试（需要大内存）
```bash
# 注意：包含模型加载测试，需要约 6GB+ 内存
pytest

# 不要使用并行运行完整测试，会导致 OOM
# ❌ pytest -n auto  # 会同时加载多个模型副本
```

### 运行慢速/模型测试
```bash
# 单独运行模型测试（顺序执行，共享模型实例）
pytest -m slow -v
```

### 运行特定测试文件
```bash
pytest tests/test_model_registry.py
```

### 运行特定测试函数
```bash
pytest tests/test_model_registry.py::test_list_architectures
```

### 查看覆盖率报告
```bash
# 生成覆盖率报告
pytest --cov=model_loader --cov=models --cov=utils --cov=config

# 生成 HTML 格式的详细报告
pytest --cov=model_loader --cov=models --cov=utils --cov=config --cov-report=html
```

### 只运行失败的测试
```bash
pytest --lf
```

### 详细输出
```bash
pytest -vv
```

### 显示打印输出
```bash
pytest -s
```

## 测试标记

项目中定义了以下测试标记：

- `@pytest.mark.slow` - 标记慢速测试（需要加载大模型，约 3GB 内存）
- `@pytest.mark.integration` - 标记集成测试
- `@pytest.mark.semantic` - 标记语义质量测试（验证模型生成的文本是否有意义）

### 跳过慢速测试（推荐日常开发使用）
```bash
pytest -m "not slow"
```

### 只运行慢速测试
```bash
pytest -m slow
```

### 只运行集成测试
```bash
pytest -m integration
```

### 只运行语义质量测试
```bash
pytest -m semantic
```

## 注意事项

⚠️ **内存管理**
- 模型测试（标记为 `@pytest.mark.slow`）会加载 2.9GB 的 Qwen 模型
- 使用 pytest fixture 在同一模块的测试间共享模型实例，避免重复加载
- **不要对包含模型的测试使用并行运行** (`-n` 参数)，会导致多个模型副本同时加载，造成 OOM
- 快速测试可以安全地并行运行：`pytest -m "not slow" -n 4`

## CI/CD 集成

在 CI 环境中运行测试的推荐命令：

```bash
# 快速测试（可并行）
pytest -m "not slow" -n auto --cov --cov-report=xml --cov-report=term

# 如果 CI 有足够内存，可以运行完整测试
pytest --cov --cov-report=xml --cov-report=term
```

## 测试文件说明

- `test_model_registry.py` - 模型注册表测试（快速）
- `test_path_utils.py` - 路径工具测试（快速）
- `test_qwen_forward.py` - Qwen 模型前向传播测试（慢速，需要模型）
- `test_generation.py` - 生成逻辑测试（慢速，需要模型）
- `test_end_to_end.py` - 端到端集成测试（慢速，需要模型）
- `test_semantic_quality.py` - 语义质量测试（慢速，需要模型）
  - **黄金样本测试**：验证模型对特定 prompt 生成预期内容
  - **基础质量检查**：检测重复、乱码、token 多样性等问题
  - 用于捕获让模型"坏掉"的改动 - 模型仍能运行但生成无意义文本
