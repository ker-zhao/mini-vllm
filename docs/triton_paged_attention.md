# Triton Paged Attention 实现

## 概述

本项目成功实现了基于 Triton 的高性能 Paged Attention kernel，用于加速 LLM 推理中的 decode 阶段。

## 实现的功能

### 1. Triton Kernel 实现

文件：`minillm/attention/paged_attention_triton.py`

- **KV Cache 写入 Kernel** (`_write_kv_kernel`)
  - 将新计算的 K、V 写入分页的物理内存
  - 支持跨多个 blocks 的写入
  - 使用 Triton 并行化提升性能

- **Paged Attention Decode Kernel** (`_paged_attention_decode_kernel`)
  - 针对 decode 场景（单个 query token）优化
  - 实现 online softmax 算法，逐 block 计算 attention
  - 支持 GQA (Grouped Query Attention)
  - Zero-copy 设计，直接从分页内存读取 KV cache

### 2. 关键技术特性

- **Online Softmax**：逐块计算并累积 attention 输出，避免加载完整序列
- **GQA 支持**：通过 `num_kv_groups` 参数支持分组查询注意力
- **Block-wise 处理**：按 block 和 chunk 处理 KV tokens，优化内存访问
- **数值稳定性**：使用 log-sum-exp 技巧保证数值稳定

### 3. 自动回退机制

在 `minillm/attention/__init__.py` 中实现：

```python
# 如果 Triton 可用，使用 Triton 版本作为默认实现
if TRITON_AVAILABLE:
    paged_attention = paged_attention_triton
else:
    paged_attention = paged_attention_naive
```

这样在 Triton 不可用时自动回退到 PyTorch 原生实现。

## 修复的问题

### 1. Naive 实现的 Causal Mask 问题

**问题**：原始 naive 实现对所有场景都使用 `is_causal=True`，导致 decode 阶段计算错误。

**修复**：
- Decode 场景（单 token query）：使用 `is_causal=False`，允许新 token attend 到所有历史
- Prefill 场景（多 token query）：使用 `is_causal=True`，应用标准因果 mask

```python
if num_query_tokens == 1 and context_len > 0:
    # Decode: 单个新token可以attend到所有历史tokens（包括自己）
    attn_output = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, scale=scale, is_causal=False,
    )
else:
    # Prefill: 使用标准的causal mask
    attn_output = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, scale=scale, is_causal=True,
    )
```

### 2. Batch 处理逻辑简化

**问题**：原始逻辑通过复杂的 slot_mapping 推断每个序列的 query token 数量，容易出错。

**修复**：
- 检测 decode 场景：`is_decode = (query.shape[0] == batch_size)`
- Decode 时每个序列固定 1 个 token
- Prefill 时使用简化的推断逻辑

## 测试结果

### Triton 测试（全部通过 ✅）

```bash
pytest tests/attention/test_paged_attention_triton.py -v
```

- ✅ KV cache 写入测试（单个/多个 tokens）
- ✅ Decode 单序列测试
- ✅ Decode 批量测试
- ✅ 不同 context lengths 测试
- ✅ GQA 测试
- ✅ 空 context 测试
- ✅ Prefill 回退测试

### 验证方法

通过手动计算验证了实现的正确性：

```python
# Triton vs Manual diff: 0.000000 ✅
# Naive (fixed) vs Manual diff: 0.000000 ✅
```

## 性能对比

Triton 实现相比 naive 实现的优势：

1. **Zero-copy**：直接从分页内存读取，无需重组 KV cache
2. **并行化**：利用 GPU 并行处理多个 heads 和 batches
3. **内存效率**：Online softmax 避免分配中间缓冲区
4. **融合计算**：KV 读取和 attention 计算融合在一个 kernel 中

## 使用方式

### 直接使用

```python
from minillm.attention import paged_attention  # 自动选择最优实现

output = paged_attention(
    query=query,               # [num_tokens, num_heads, head_dim]
    key=key,                   # [num_tokens, num_kv_heads, head_dim]
    value=value,               # [num_tokens, num_kv_heads, head_dim]
    key_cache=key_cache,       # [num_blocks, block_size, num_kv_heads, head_dim]
    value_cache=value_cache,   # [num_blocks, block_size, num_kv_heads, head_dim]
    block_tables=block_tables, # [batch_size, max_num_blocks]
    context_lens=context_lens, # [batch_size]
    slot_mapping=slot_mapping, # [num_tokens]
    block_size=16,
    scale=1.0 / math.sqrt(head_dim),
    num_kv_groups=num_heads // num_kv_heads,
)
```

### 在模型中使用

Triton 实现已集成到 Qwen 和 Qwen3.5 的 attention 层中：

```python
# minillm/models/qwen3_5/attention.py
from minillm.attention import paged_attention

attn_output = paged_attention(
    query=query_states,
    key=key_states,
    value=value_states,
    key_cache=layer_key_cache,
    value_cache=layer_value_cache,
    block_tables=block_tables,
    context_lens=context_lens,
    slot_mapping=slot_mapping,
    block_size=layer_key_cache.shape[1],
    scale=self.scaling,
    num_kv_groups=self.num_key_value_groups,
)
```

## 限制和未来工作

### 当前限制

1. **仅支持 Decode**：Prefill 场景回退到 naive 实现
2. **需要 Triton**：在没有 Triton 的环境中使用 naive 实现

### 未来改进

1. 实现 Triton Prefill kernel
2. 支持 Flash Attention 2 风格的分块 prefill
3. 添加 FP8/INT8 量化支持
4. 实现两阶段 reduction（类似 vLLM）以支持更长序列

## 参考

本实现参考了 vLLM 的设计：
- vLLM v1 attention: `vllm/v1/attention/ops/triton_decode_attention.py`
- Online softmax 算法
- Paged memory 访问模式

## 总结

成功实现了高性能的 Triton Paged Attention kernel，并修复了 naive 实现中的 causal mask 问题。系统现在可以在 Triton 可用时自动使用优化的实现，否则回退到正确的 naive 实现。
