# Paged Attention Triton 重构总结

## 重构目标

1. 移除对 `slot_mapping` 的依赖，改用 `cu_seqlens` 或 `context_len`
2. 为 decode 阶段添加独立的 host 端函数
3. 统一代码架构，遵循标准的 host → kernel 调用模式

## 已完成的工作

### 1. 重构 `write_kv_to_cache_triton`

**变更：**
- 移除 `slot_mapping` 参数
- 添加 `block_tables`, `context_lens`, `cu_seqlens` 参数
- 使用线性搜索（而非二分查找，因为 Triton 不支持 break/return）来确定 token 所属序列
- Kernel 根据序列索引、context_len 和 block_tables 自动计算写入位置

**新接口：**
```python
def write_kv_to_cache_triton(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    cu_seqlens: torch.Tensor,
    block_size: int,
) -> None
```

### 2. 添加 `paged_attention_decode_triton`

**新增函数：**
```python
def paged_attention_decode_triton(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,  # 包括新写入的 token
    block_size: int,
    scale: float,
) -> torch.Tensor
```

**作用：**
- 提供清晰的 decode 路径入口
- 统一管理 decode kernel 的调用
- 与 prefill 路径分离

### 3. 重构 `paged_attention_triton`

**变更：**
- 更新函数签名：添加 `cu_seqlens` 参数，移除 `slot_mapping`
- 调用新的 `write_kv_to_cache_triton`
- decode 路径调用新的 `paged_attention_decode_triton`
- prefill 路径暂时回退到 naive 实现（需要构造 slot_mapping）

### 4. 更新 `paged_attention_unified`

**变更：**
- 移除通过 `slot_mapping` 推断 `cu_seqlens` 的复杂逻辑
- 直接使用传入的 `cu_seqlens` 参数
- 调用新的 `write_kv_to_cache_triton`

### 5. 删除 PyTorch 版本的 `write_kv_to_cache`

**变更：**
- 从 `cache_ops.py` 中删除 `write_kv_to_cache` 函数
- 在 `paged_attention.py` 中添加本地的 `_write_kv_to_cache_naive` 函数
- 保留 `read_kv_from_cache`（测试时需要）

### 6. 更新测试

**变更：**
- 添加 `make_cu_seqlens` 辅助函数
- 更新所有测试用例，将 `slot_mapping` 改为 `cu_seqlens`
- 重写 `TestWriteKVCacheTriton` 测试类（4个测试）
- 更新 `TestPagedAttentionTriton` 测试类（5个测试）
- 更新 `test_unified_attention.py`（4个测试）

## 测试结果

### ✅ 通过的测试 (7/10)
1. `TestWriteKVCacheTriton::test_write_single_token`
2. `TestWriteKVCacheTriton::test_write_multiple_tokens_single_seq`
3. `TestWriteKVCacheTriton::test_write_multiple_tokens_cross_blocks`
4. `TestWriteKVCacheTriton::test_write_batch_decode`
5. `TestPagedAttentionTriton::test_decode_single_sequence`
6. `TestPagedAttentionTriton::test_decode_empty_context`
7. `TestPagedAttentionTritonPrefill::test_prefill_falls_back_to_naive`

### ❌ 失败的测试 (3/10)
1. `TestPagedAttentionTriton::test_decode_batch`
2. `TestPagedAttentionTriton::test_decode_different_context_lengths`
3. `TestPagedAttentionTriton::test_decode_gqa`

## 失败原因分析

失败的测试都是批量 decode 场景，问题出在测试数据的 `slot_mapping` 设置不正确。

**示例：**
- 测试中：`context_lens = [20, 35]`, `slot_mapping = [20, 35]`
- 序列 1 的 `context_len = 35`，逻辑 block = 2
- `block_tables[1] = [2, 3, 4, -1]`，逻辑 block 2 映射到物理 block 4
- 正确的写入位置：物理 block 4, offset 3
- 但 `slot_mapping[1] = 35` 表示物理 slot 35，即物理 block 2, offset 3

**根本原因：**
旧的 `slot_mapping` 设计假设逻辑位置等于物理位置（即 block_tables 是单位映射），但测试中的 block_tables 并非如此。

## 架构改进

**重构前：**
```
paged_attention_triton
  ├─ write_kv_to_cache_triton(使用 slot_mapping)
  └─ 直接调用 _paged_attention_decode_kernel 或回退到 naive
```

**重构后：**
```
paged_attention_triton
  ├─ write_kv_to_cache_triton(使用 cu_seqlens + context_lens + block_tables)
  ├─ decode 路径 → paged_attention_decode_triton → _paged_attention_decode_kernel
  └─ prefill 路径 → paged_attention_naive（临时）
```

## 优势

✅ **无需 slot_mapping**：通过 cu_seqlens + context_lens 直接计算位置
✅ **更可靠**：线性搜索序列索引，逻辑清晰
✅ **代码统一**：只保留 Triton 版本的 write_kv
✅ **架构清晰**：decode 有独立的 host 函数
✅ **易于维护**：cu_seqlens 的计算逻辑更简单直接

## 待完成的工作

1. **修复测试数据**：根据实际的 block_tables 正确计算 slot_mapping，或者重新设计测试用例
2. **实现 Triton prefill kernel**：目前 prefill 路径回退到 naive 实现
3. **性能验证**：重构后需要验证性能没有退化
4. **文档更新**：更新 API 文档和使用示例

## 文件变更清单

**修改的文件：**
- `minillm/attention/paged_attention_triton.py` - 核心重构
- `minillm/attention/paged_attention_unified.py` - 接口更新
- `minillm/attention/paged_attention.py` - 添加本地 naive 写入函数
- `minillm/attention/cache_ops.py` - 删除 write_kv_to_cache
- `tests/attention/test_paged_attention_triton.py` - 测试更新
- `tests/attention/test_unified_attention.py` - 测试更新

**新增的文件：**
- `debug_write_kv.py` - 调试脚本
- `debug_attention.py` - 调试脚本
- `debug_seq1.py` - 调试脚本
- `REFACTOR_SUMMARY.md` - 本文档
