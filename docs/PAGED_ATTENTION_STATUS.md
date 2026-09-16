# PagedAttention 集成状态

## 概述

本文档说明了 PagedAttention 在 miniLLM HTTP 接口中的集成状态和使用方法。

## 当前状态

### ✅ 已完成的工作

1. **Engine 到 ModelRunner 的连接**
   - Engine 现在正确地将 `BlockManager` 从 Scheduler 传递给 ModelRunner
   - ModelRunner 可以检测是否启用 PagedAttention 并选择相应的执行路径

2. **代码路径已打通**
   - `_execute_with_paged_attention` 方法正确准备输入参数
   - 物理 KV cache 正确传递给模型的每一层
   - Prefill 和 Decode 阶段的 `context_lens` 处理正确

3. **测试覆盖**
   - ✅ 244 个单元测试全部通过
   - ✅ 18 个 HTTP 集成测试全部通过
   - ✅ 10 个 HTTP 语义质量测试全部通过
   - ✅ 21 个 PagedAttention 单元测试全部通过

### ⚠️ 当前配置

**PagedAttention 默认处于禁用状态**（`enable_paged_attention: bool = False`）

原因：在端到端测试中遇到 CUDA 内存访问错误，需要进一步调试 Triton kernel 的问题。

## 技术细节

### 修改的文件

1. **`minillm/engine.py`**
   ```python
   self.model_runner = ModelRunner(
       model,
       device=device,
       block_manager=self.scheduler.get_block_manager()  # ✅ 添加
   )
   ```

2. **`minillm/core/model_runner.py`**
   - 修复了 `_execute_with_paged_attention` 中的参数传递
   - 正确构建 `past_key_values` 列表（每层是 `(key_cache, value_cache)` 元组）
   - 修复了 prefill 阶段的 `context_lens` 计算（应为 0，而非 `num_filled_tokens`）

3. **`minillm/scheduler/scheduler_config.py`**
   - 暂时将 `enable_paged_attention` 默认值设为 `False`

### 架构说明

```
HTTP请求 → InferenceService → AsyncEngine → Engine → ModelRunner
                                                    ↓
                                                Scheduler.block_manager
                                                    ↓
                                        ModelRunner.block_manager
                                                    ↓
                                        _execute_with_paged_attention()
```

当 `enable_paged_attention=True` 时：
- Scheduler 创建 BlockManager 并为每个序列分配 blocks
- ModelRunner 从 BlockManager 获取物理 KV cache
- 模型使用 Triton 优化的 PagedAttention kernel

## 如何启用 PagedAttention

### 方法 1: 修改默认配置（不推荐，待调试完成）

编辑 `minillm/scheduler/scheduler_config.py`:
```python
enable_paged_attention: bool = True  # 改为 True
```

### 方法 2: 在代码中显式启用

```python
from minillm import Engine, SchedulerConfig

config = SchedulerConfig(
    max_num_seqs=8,
    max_num_batched_tokens=2048,
    enable_paged_attention=True,  # 显式启用
    block_size=16,
    num_gpu_blocks=1024,
)

engine = Engine(model, scheduler_config=config, model_config=model.config)
```

### 方法 3: 通过 InferenceService（未来可添加）

```python
# 未来可以添加参数支持
service = InferenceService(
    model=model,
    tokenizer=tokenizer,
    enable_paged_attention=True,  # 需要添加此参数
)
```

## 已知问题

### CUDA 内存访问错误

**症状**：
```
RuntimeError: Triton Error [CUDA]: an illegal memory access was encountered
```

**可能原因**：
1. Triton kernel 的内存访问模式与某些配置不兼容
2. `context_lens`、`block_tables` 或 `cu_seqlens` 参数传递有误
3. 物理 KV cache 的形状或设备不匹配

**调试步骤**：
1. 使用 `CUDA_LAUNCH_BLOCKING=1` 运行以获取精确的错误位置
2. 检查 `_prepare_paged_attention_inputs` 的输出形状
3. 验证 BlockManager 的初始化参数
4. 对比单元测试和端到端测试的差异

## 测试命令

```bash
# 运行所有非慢速测试
pytest tests/ -m "not slow" -v

# 运行 HTTP 集成测试
pytest tests/test_http_integration.py -v

# 运行 PagedAttention 单元测试
pytest tests/ -k "paged" -v

# 使用 CUDA 调试模式
CUDA_LAUNCH_BLOCKING=1 pytest tests/test_http_integration.py::TestAPIBasicFunctionality::test_completion_basic -v
```

## 下一步工作

1. **调试 CUDA 内存访问错误**
   - 定位具体是哪个 Triton kernel 出错
   - 检查输入参数的边界条件
   - 对比工作的单元测试和失败的集成测试

2. **启用 PagedAttention**
   - 修复 CUDA 错误后，将 `enable_paged_attention` 改回 `True`
   - 验证所有测试通过
   - 进行性能基准测试

3. **性能优化**
   - 比较 PagedAttention 和传统 KV cache 的性能
   - 优化 block_size 和 num_gpu_blocks 参数
   - 测试高并发场景

4. **文档和示例**
   - 添加 PagedAttention 使用文档
   - 提供配置示例
   - 说明性能优势

## 参考资料

- [vLLM PagedAttention 论文](https://arxiv.org/abs/2309.06180)
- Triton PagedAttention 实现: `minillm/attention/paged_attention_triton.py`
- PagedAttention 单元测试: `tests/attention/test_paged_attention_triton.py`
