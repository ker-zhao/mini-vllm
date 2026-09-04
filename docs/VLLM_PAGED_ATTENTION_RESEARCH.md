# vLLM Paged Attention 实现调研报告

## 一、核心发现

### 1.1 vLLM 的 Attention 策略

**关键发现**：你之前看到的说法是**部分正确**的，但需要澄清细节。

#### vLLM 的实际做法：

1. **FlashAttention Backend** (`flash_attn.py`)
   - `forward_includes_kv_cache_update: bool = False`（第 118 行）
   - 这意味着 FlashAttention 本身**不包含** KV cache 更新
   - KV cache 的写入是在调用 FlashAttention **之后**单独进行的

2. **KV Cache 写入时机**（第 1244 行）
   ```python
   reshape_and_cache_flash(
       key,
       value,
       key_cache,
       value_cache,
       slot_mapping,
       self.kv_cache_dtype,
       layer._k_scale,
       layer._v_scale,
   )
   ```
   - 这个函数在 **prefill 和 decode 阶段都会被调用**
   - 它负责将新计算的 K 和 V 写入 paged KV cache

3. **FlashAttention 的角色**（第 1162 行）
   ```python
   flash_attn_varlen_func(
       q=query[:num_actual_tokens],
       k=key_cache,           # 从 paged cache 读取
       v=value_cache,         # 从 paged cache 读取
       out=output[:num_actual_tokens],
       cu_seqlens_q=cu_seqlens_q,
       max_seqlen_q=max_seqlen_q,
       seqused_k=seqused_k,
       max_seqlen_k=max_seqlen_k,
       block_table=block_table,  # 传入 block table
       ...
   )
   ```
   - FlashAttention 在 **prefill 和 decode 阶段都使用相同的函数**
   - 它从 paged KV cache 中读取历史的 K 和 V
   - 使用 `block_table` 来定位物理 blocks

### 1.2 关键区别：Prefill vs Decode

```
┌─────────────────────────────────────────────────────────────┐
│                   Prefill 阶段                              │
├─────────────────────────────────────────────────────────────┤
│ 1. Q, K, V projection: [seq_len=100, hidden_size]         │
│ 2. reshape_and_cache_flash: 将新的 K, V 写入 blocks       │
│ 3. flash_attn_varlen_func:                                 │
│    - Q: [100, num_heads, head_dim]                         │
│    - K_cache: 从 blocks 读取（刚写入的）                   │
│    - V_cache: 从 blocks 读取（刚写入的）                   │
│    - 使用 block_table 定位                                 │
│    - max_query_len=100, max_seq_len=100                    │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                   Decode 阶段                               │
├─────────────────────────────────────────────────────────────┤
│ 1. Q, K, V projection: [seq_len=1, hidden_size]            │
│ 2. reshape_and_cache_flash: 将新的 K, V 追加到 blocks      │
│ 3. flash_attn_varlen_func:                                 │
│    - Q: [1, num_heads, head_dim]                           │
│    - K_cache: 从 blocks 读取（历史 + 刚追加的）            │
│    - V_cache: 从 blocks 读取（历史 + 刚追加的）            │
│    - 使用 block_table 定位                                 │
│    - max_query_len=1, max_seq_len=101                      │
└─────────────────────────────────────────────────────────────┘
```

**关键点**：
- ✅ **相同**：prefill 和 decode 都使用 `flash_attn_varlen_func`（同一个 kernel）
- ✅ **相同**：都使用 paged KV cache（通过 block_table 访问）
- ❌ **不同**：只是输入形状不同（`max_query_len` 不同）

### 1.3 为什么你看到的说法"不完全准确"

原始说法：
> "vLLM 实际上在 prefill 阶段往往用 FlashAttention（或其变体），在 decode 阶段用自己写的 paged_attention kernel 来配合分页 KV Cache。"

**实际情况**：
1. ✅ **正确部分**：vLLM 确实使用 FlashAttention
2. ❌ **不准确部分**：
   - FlashAttention 在 **prefill 和 decode 都使用**，不是只在 prefill
   - vLLM 没有为 decode 单独写一个不同的 kernel
   - FlashAttention 本身已经支持 paged KV cache（通过 `block_table` 参数）

### 1.4 vLLM 还有其他 Attention Backend

除了 FlashAttention，vLLM 还提供了：
- **Triton Attention** (`triton_attn.py`)：
  - 使用 Triton 编写的自定义 kernel
  - 也分为 `triton_prefill_attention` 和 `triton_decode_attention`
  - 用于不支持 FlashAttention 的硬件或特殊场景

- **FlashInfer** (`flashinfer.py`)：
  - 另一个高性能 attention 库
  - 也支持 paged attention

## 二、对我们实现计划的影响

### 2.1 我原来的计划

在我的原计划中（`PAGED_ATTENTION_PLAN.md`），我打算：

**Phase 2: Paged Attention 计算**
- Step 2.1: 实现 `paged_attention_prefill`
- Step 2.2: 实现 `paged_attention_decode`

**我的想法**：
1. **Prefill 阶段**：
   - 计算 Q @ K^T，得到 attention weights
   - 同时将 K, V **写入** block cache
   - 使用标准的 attention 计算（可能用 PyTorch 原生或 xFormers）

2. **Decode 阶段**：
   - 从 block cache **读取**历史的 K, V
   - 计算 attention（只有 1 个 query token）
   - 将新的 K, V **追加**到 block cache

### 2.2 根据 vLLM 调研后的建议

基于 vLLM 的实现，我建议采用以下策略：

#### 策略 A：统一的 Attention 接口（推荐）

```python
def paged_attention(
    query: torch.Tensor,              # [batch, num_heads, query_len, head_dim]
    key: torch.Tensor,                # [batch, num_heads, key_len, head_dim] - 新计算的
    value: torch.Tensor,              # [batch, num_heads, value_len, head_dim] - 新计算的
    key_cache: torch.Tensor,          # [num_blocks, num_kv_heads, block_size, head_dim]
    value_cache: torch.Tensor,        # [num_blocks, num_kv_heads, block_size, head_dim]
    block_tables: torch.Tensor,       # [batch, max_num_blocks]
    context_lens: torch.Tensor,       # [batch] - 每个序列的历史长度
    slot_mapping: torch.Tensor,       # [total_tokens] - 新 token 写入位置
    block_size: int,
    scale: float,
) -> torch.Tensor:
    """
    统一的 paged attention 实现，同时处理：
    1. 将新的 K, V 写入 cache（通过 slot_mapping）
    2. 从 cache 读取完整的 K, V（通过 block_tables）
    3. 计算 attention

    适用于 prefill 和 decode 阶段
    """
    # 1. 写入新的 K, V 到 cache
    write_kv_to_cache(key, value, key_cache, value_cache, slot_mapping, block_size)

    # 2. 从 cache 读取完整的 K, V（包括刚写入的）
    full_key = read_from_cache(key_cache, block_tables, context_lens, block_size)
    full_value = read_from_cache(value_cache, block_tables, context_lens, block_size)

    # 3. 计算 attention（PyTorch 原生实现）
    attn_output = torch.nn.functional.scaled_dot_product_attention(
        query, full_key, full_value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=True,
        scale=scale,
    )

    return attn_output
```

**优点**：
- ✅ 代码简洁，prefill 和 decode 共享逻辑
- ✅ 易于测试和维护
- ✅ 与 vLLM 的设计理念一致

**缺点**：
- ❌ 性能可能不是最优（后续可以优化）

#### 策略 B：分离的读写操作（备选）

如果你担心性能，也可以分离读写：

```python
# 先写入
def write_kv_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_size: int,
) -> None:
    """将新的 K, V 写入 paged cache"""
    pass

# 再读取并计算 attention
def paged_attention_compute(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    block_size: int,
    scale: float,
) -> torch.Tensor:
    """从 paged cache 读取 K, V 并计算 attention"""
    pass
```

### 2.3 更新后的实现步骤

**Phase 2: Paged Attention 计算**

#### Step 2.1: KV Cache 读写工具
- [ ] **实现** `write_kv_to_cache()`（`minillm/attention/cache_ops.py`）
  - 将 K, V 写入指定的 cache slots
- [ ] **实现** `read_kv_from_cache()`
  - 根据 block_table 读取完整的 K, V
- [ ] **测试** `tests/attention/test_cache_ops.py`
  - 测试写入和读取的正确性
  - 测试跨 block 的边界情况

#### Step 2.2: 统一的 Paged Attention
- [ ] **实现** `paged_attention()`（`minillm/attention/paged_attention.py`）
  - 集成 KV cache 读写
  - 使用 PyTorch 原生的 scaled_dot_product_attention
  - 支持 GQA（Grouped Query Attention）
- [ ] **测试** `tests/attention/test_paged_attention.py`
  - 测试 prefill 场景（query_len > 1）
  - 测试 decode 场景（query_len = 1）
  - 对比原生 attention 的数值正确性
  - 测试批量处理

## 三、关键技术细节

### 3.1 Slot Mapping

vLLM 使用 `slot_mapping` 来指定新 token 的写入位置：

```python
slot_mapping: torch.Tensor  # [total_tokens]
# 例如：[0, 1, 2, ..., 15, 16, 17, ...]
#       ↑ block 0          ↑ block 1
```

每个 slot 对应一个物理位置：
```
slot_id = block_id * block_size + offset_in_block
```

### 3.2 Block Table

每个序列维护一个 block table：
```python
block_tables: torch.Tensor  # [batch_size, max_num_blocks]
# 例如序列 0: [3, 7, 15, -1, -1, ...]  # -1 表示未使用
#       序列 1: [2, 8, -1, -1, ...]
```

### 3.3 Context Length

用于指示每个序列的有效 token 数：
```python
context_lens: torch.Tensor  # [batch_size]
# 例如：[100, 50, 75]  # 序列 0 有 100 个 tokens
```

这样可以避免读取未使用的 blocks。

## 四、性能优化路径

### 第一阶段：PyTorch 原生实现
- 使用 `torch.nn.functional.scaled_dot_product_attention`
- 简单、可靠、易于调试
- 性能足够用于开发和测试

### 第二阶段：集成 xFormers 或 Flash Attention
- 使用 `xformers.ops.memory_efficient_attention`
- 或直接集成 Flash Attention 库
- 需要处理 paged KV cache 的格式转换

### 第三阶段：自定义 Triton Kernel
- 参考 vLLM 的 Triton 实现
- 针对 paged KV cache 优化
- 最高性能，但复杂度高

## 五、总结与建议

### 5.1 对原计划的调整

**原计划**：
```
Phase 2: Paged Attention 计算
  ├─ Step 2.1: Prefill Attention
  └─ Step 2.2: Decode Attention
```

**更新后的计划**：
```
Phase 2: Paged Attention 计算
  ├─ Step 2.1: KV Cache 读写工具
  └─ Step 2.2: 统一的 Paged Attention（支持 prefill 和 decode）
```

### 5.2 核心变化

1. **不再分离 prefill 和 decode 的 attention 实现**
   - 使用统一的接口
   - 通过参数（query_len, context_len）自动适配

2. **KV Cache 读写是独立的操作**
   - 先写入新的 K, V
   - 再从 cache 读取完整的 K, V
   - 最后计算 attention

3. **初版使用 PyTorch 原生实现**
   - 优先保证正确性
   - 后续逐步优化性能

### 5.3 回答你的问题

> "你原来的计划是怎样的呢，在 prefill 阶段你是打算怎么做的呢？"

**我原来的想法**：
- 我打算在 prefill 阶段，边计算 attention 边写入 KV cache
- 认为 prefill 和 decode 需要不同的实现
- 可能会有一些重复的逻辑

**现在的改进**：
- 统一接口，减少代码重复
- 遵循 vLLM 的成熟设计
- 更容易测试和维护

你觉得这个调整后的方案如何？我们可以讨论后再开始实施。
