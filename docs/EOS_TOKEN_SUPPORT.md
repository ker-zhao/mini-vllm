# EOS Token 支持文档

## 概述

为 `Qwen3_5ForCausalLM.generate()` 方法添加了 EOS token 检测支持，使其能够在遇到结束标记时提前停止生成。

## 修改内容

### 1. 模型层面修改

**文件**: `minillm/models/qwen3_5/model.py`

在 `Qwen3_5ForCausalLM.generate()` 方法中：

- **新增参数**: `eos_token_id: int | None = None`
  - 可选参数，默认为 `None`
  - 当提供时，生成过程中遇到该 token 会立即停止

- **检测位置**:
  - Prefill 后第一个生成的 token
  - Decode 循环中每个生成的 token

```python
# Prefill 后检测
if eos_token_id is not None and next_token.item() == eos_token_id:
    return generated_ids

# Decode 循环中检测
if eos_token_id is not None and next_token.item() == eos_token_id:
    break
```

### 2. 测试层面修改

**文件**: `tests/test_qwen3_5_semantic_quality.py`

在 `generate_text()` 辅助函数中：
- 自动从 tokenizer 获取 `eos_token_id`
- 传递给 `model.generate()` 方法

```python
eos_token_id = tokenizer.eos_token_id
output_ids = model.generate(
    input_ids,
    max_new_tokens=max_new_tokens,
    temperature=temperature,
    top_k=50,
    eos_token_id=eos_token_id,
)
```

### 3. 新增测试文件

**文件**: `tests/test_eos_token_support.py`

包含 4 个测试用例：
1. `test_generate_without_eos_token`: 验证不提供 eos_token_id 时生成完整长度
2. `test_generate_with_eos_token_stops_early`: 验证遇到 EOS token 时提前停止
3. `test_generate_with_eos_token_first_position`: 验证第一个 token 就是 EOS 的情况
4. `test_generate_backwards_compatibility`: 验证向后兼容性

## 使用方法

### 基本使用

```python
from transformers import AutoTokenizer
from minillm.models.qwen3_5 import Qwen3_5ForCausalLM

# 加载模型和 tokenizer
model = Qwen3_5ForCausalLM(config)
tokenizer = AutoTokenizer.from_pretrained(model_path)

# 准备输入
input_ids = tokenizer("你好，", return_tensors="pt").input_ids

# 生成文本（带 EOS 检测）
output_ids = model.generate(
    input_ids,
    max_new_tokens=50,
    temperature=0.8,
    eos_token_id=tokenizer.eos_token_id,  # 提供 EOS token ID
)

# 解码
text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
```

### 不使用 EOS 检测（向后兼容）

```python
# 不传 eos_token_id 参数，和之前行为一致
output_ids = model.generate(
    input_ids,
    max_new_tokens=50,
    temperature=0.8,
)
```

## 设计要点

1. **向后兼容**: `eos_token_id` 是可选参数，默认 `None`，不影响现有代码
2. **简单实现**: 只在两个位置添加检测，代码改动最小化
3. **测试覆盖**: 多个测试用例确保功能正确性

## 与 Generator.generate() 的区别

- `Generator.generate()` (在 `generation/generator.py` 中): 已经有完整的 EOS 和 stop_sequences 检测
- `model.generate()`: 简化版本，主要用于测试，现在也支持 EOS 检测
- 生产环境推荐使用通过 `Engine` → `ModelRunner` → `Scheduler` 的完整流程

## 测试结果

所有测试通过：
- ✅ `tests/test_eos_token_support.py` - 4/4 通过
- ✅ `tests/test_qwen3_5_model.py` - 10/10 通过
- ✅ `tests/test_qwen3_5_semantic_quality.py` - 使用 EOS token 检测

## 停止序列（stop）支持

`stop` 参数已完整实现，语义如下：

- 请求层把每个停止字符串编码为一个 token 序列（`GenerationRequest.stop_sequences`）
- 调度器按**尾部序列整体匹配**判定停止（`GenerationRequest.matched_stop_length`），
  命中的 token 会被剥离，不出现在输出里
- 流式路径通过回退缓冲保证停止文本不会提前发出（见 `InferenceService.generate_stream`）
- `/v1/completions` 与 `/v1/chat/completions` 行为一致
  （chat 接口当前整体停用，见 `minillm/server/routes.py` 的 `ENABLE_CHAT_API`）

## 未来扩展

如果需要更复杂的停止条件，可以考虑：
- 支持正则或自定义停止条件函数

但对于当前的测试场景，单个 EOS token 检测已经足够。
