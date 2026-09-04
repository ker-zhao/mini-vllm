# Paged Attention 实现计划（修正版）

## ⚠️ 重要修正

**之前的错误理解**：
```python
# ❌ 错误：先读到连续内存再计算
full_k = read_from_cache(key_cache, block_tables, context_lens)
full_v = read_from_cache(value_cache, block_tables, context_lens)
output = scaled_dot_product_attention(query, full_k, full_v)
```

**正确的 Paged Attention**：
```python
# ✅ 正确：直接在不连续的 blocks 上计算
output = paged_attention_kernel(
    query,
    key_cache,      # 物理 KV cache，不连续
    value_cache,    # 物理 KV cache，不连续
    block_tables,   # 逻辑到物理的映射
    context_lens,
)
# kernel 内部逐块迭代，动态计算物理地址，在线累积结果
```

## 一、核心原理

### 1.1 Paged Attention 的计算流程

```
对于每个 query token：
  初始化 acc = 0, max_score = -inf, sum_exp = 0

  for each logical_block in block_table:
      # 🔑 动态计算物理地址
      physical_block_id = block_table[logical_block]

      for each token in physical_block:
          # 🔑 直接从物理地址加载 K, V
          k = key_cache[physical_block_id, token_offset, :]
          v = value_cache[physical_block_id, token_offset, :]

          # 🔑 在线计算 attention score
          score = query @ k.T * scale

          # 🔑 在线更新 softmax（数值稳定版本）
          new_max = max(max_score, score)
          exp_score = exp(score - new_max)
          rescale = exp(max_score - new_max)

          acc = acc * rescale + exp_score * v
          sum_exp = sum_exp * rescale + exp_score
          max_score = new_max

  output = acc / sum_exp
```

**关键点**：
- ✅ **逐块访问**：按 logical block 顺序遍历
- ✅ **动态寻址**：通过 block_table 查找物理块
- ✅ **在线计算**：增量更新 attention output
- ✅ **零拷贝**：不需要重组 KV cache

### 1.2 为什么不能先拷贝到连续内存？

**性能问题**：
```
假设：
- Batch size = 32
- Sequence length = 2048
- KV cache 大小 = 32 * 2048 * 2 * 32 * 128 = 512 MB

如果先拷贝：
1. 内存带宽：512 MB * 2 (读+写) = 1024 MB
2. 额外内存：512 MB temporary buffer
3. 总时间 = 拷贝时间 + attention 时间

直接在 paged cache 上计算：
1. 内存带宽：512 MB * 1 (只读)
2. 额外内存：0
3. 总时间 = attention 时间
```

**内存问题**：
- 长序列场景下，拷贝会占用大量临时内存
- Paged attention 的目的就是为了节省内存

## 二、实现方案

### 2.1 分阶段实现策略

#### Phase 1: PyTorch 原生实现（用于验证正确性）
**目标**：实现一个简单但正确的版本，用于测试和对比

```python
def paged_attention_naive(
    query: torch.Tensor,              # [num_tokens, num_heads, head_dim]
    key_cache: torch.Tensor,          # [num_blocks, block_size, num_kv_heads, head_dim]
    value_cache: torch.Tensor,        # [num_blocks, block_size, num_kv_heads, head_dim]
    block_tables: torch.Tensor,       # [batch_size, max_num_blocks]
    context_lens: torch.Tensor,       # [batch_size]
    block_size: int,
    scale: float,
) -> torch.Tensor:
    """
    PyTorch 原生实现的 paged attention（仅用于验证）

    性能不是最优，但逻辑清晰，易于调试
    """
    batch_size = block_tables.shape[0]
    num_heads = query.shape[1]
    head_dim = query.shape[2]
    num_kv_heads = key_cache.shape[2]
    num_queries_per_kv = num_heads // num_kv_heads

    outputs = []
    query_idx = 0

    for batch_idx in range(batch_size):
        context_len = context_lens[batch_idx].item()
        num_blocks = (context_len + block_size - 1) // block_size

        # 当前序列的 query（可能是多个 tokens）
        q = query[query_idx]  # [num_heads, head_dim]
        query_idx += 1

        # 逐块收集 K 和 V
        # 注意：这里为了简单起见还是先收集，但在优化版本中会逐块计算
        k_list = []
        v_list = []

        for block_idx in range(num_blocks):
            physical_block_id = block_tables[batch_idx, block_idx].item()

            # 计算当前 block 的有效 token 数
            tokens_in_block = min(block_size, context_len - block_idx * block_size)

            # 从物理块读取 K, V
            k_block = key_cache[physical_block_id, :tokens_in_block]  # [tokens, num_kv_heads, head_dim]
            v_block = value_cache[physical_block_id, :tokens_in_block]  # [tokens, num_kv_heads, head_dim]

            k_list.append(k_block)
            v_list.append(v_block)

        # 拼接所有块
        k = torch.cat(k_list, dim=0)  # [context_len, num_kv_heads, head_dim]
        v = torch.cat(v_list, dim=0)  # [context_len, num_kv_heads, head_dim]

        # GQA: 重复 KV heads
        if num_queries_per_kv > 1:
            k = k.repeat_interleave(num_queries_per_kv, dim=1)  # [context_len, num_heads, head_dim]
            v = v.repeat_interleave(num_queries_per_kv, dim=1)

        # 计算 attention
        # Q: [num_heads, head_dim]
        # K: [context_len, num_heads, head_dim]
        attn_weights = torch.einsum('hd,thd->ht', q, k) * scale  # [num_heads, context_len]
        attn_weights = torch.softmax(attn_weights, dim=-1)

        # V: [context_len, num_heads, head_dim]
        output = torch.einsum('ht,thd->hd', attn_weights, v)  # [num_heads, head_dim]
        outputs.append(output)

    return torch.stack(outputs, dim=0)  # [num_tokens, num_heads, head_dim]
```

**注意**：
- 这个版本在循环中收集 K/V，然后调用标准 attention
- **仅用于验证正确性**，不是最终版本
- 性能不佳，但逻辑清晰，易于测试

#### Phase 2: Triton Kernel 实现（高性能版本）
**目标**：实现真正的 zero-copy paged attention

```python
@triton.jit
def paged_attention_kernel(
    Q,                    # [num_tokens, num_heads, head_dim]
    K_cache,              # [num_blocks, block_size, num_kv_heads, head_dim]
    V_cache,              # [num_blocks, block_size, num_kv_heads, head_dim]
    Out,                  # [num_tokens, num_heads, head_dim]
    block_tables,         # [batch_size, max_num_blocks]
    context_lens,         # [batch_size]
    stride_qt, stride_qh, stride_qd,
    stride_kt, stride_kb, stride_kh, stride_kd,
    stride_vt, stride_vb, stride_vh, stride_vd,
    stride_ot, stride_oh, stride_od,
    stride_bt_batch, stride_bt_block,
    block_size: tl.constexpr,
    head_dim: tl.constexpr,
    num_kv_heads: tl.constexpr,
    scale: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    Paged attention Triton kernel

    Grid: (batch_size, num_heads)
    每个 program 处理一个 (batch, head) 的 attention 计算
    """
    batch_idx = tl.program_id(0)
    head_idx = tl.program_id(1)
    kv_head_idx = head_idx // (num_heads // num_kv_heads)

    # 加载上下文长度
    context_len = tl.load(context_lens + batch_idx)

    # 初始化累积器
    acc = tl.zeros([head_dim], dtype=tl.float32)
    max_score = -float('inf')
    sum_exp = 0.0

    # 加载 query
    offs_d = tl.arange(0, head_dim)
    q_ptr = Q + batch_idx * stride_qt + head_idx * stride_qh + offs_d * stride_qd
    q = tl.load(q_ptr)

    # 逐块遍历 KV cache
    num_blocks = tl.cdiv(context_len, block_size)

    for logical_block_idx in range(0, num_blocks):
        # 🔑 查找物理块 ID
        physical_block_id = tl.load(
            block_tables + batch_idx * stride_bt_batch + logical_block_idx * stride_bt_block
        )

        # 当前块的有效 token 数
        block_start = logical_block_idx * block_size
        block_end = tl.minimum(block_start + block_size, context_len)
        tokens_in_block = block_end - block_start

        # 逐 token 处理（可以用 BLOCK_N 优化）
        for token_offset in range(0, tokens_in_block, BLOCK_N):
            offs_n = token_offset + tl.arange(0, BLOCK_N)
            mask = offs_n < tokens_in_block

            # 🔑 计算 K 的物理地址
            k_ptr = (K_cache
                     + physical_block_id * stride_kb
                     + offs_n[:, None] * stride_kt
                     + kv_head_idx * stride_kh
                     + offs_d[None, :] * stride_kd)
            k = tl.load(k_ptr, mask=mask[:, None], other=0.0)

            # 🔑 计算 attention scores
            qk = tl.sum(q[None, :] * k, axis=1) * scale  # [BLOCK_N]

            # 🔑 在线更新 softmax
            new_max = tl.maximum(tl.max(qk, axis=0), max_score)
            qk_exp = tl.exp(qk - new_max)
            rescale = tl.exp(max_score - new_max)

            # 🔑 加载 V 并累积
            v_ptr = (V_cache
                     + physical_block_id * stride_vb
                     + offs_n[:, None] * stride_vt
                     + kv_head_idx * stride_vh
                     + offs_d[None, :] * stride_vd)
            v = tl.load(v_ptr, mask=mask[:, None], other=0.0)

            # 🔑 累积 output
            acc = acc * rescale + tl.sum(qk_exp[:, None] * v, axis=0)
            sum_exp = sum_exp * rescale + tl.sum(qk_exp, axis=0)
            max_score = new_max

    # 归一化并写入输出
    output = acc / sum_exp
    out_ptr = Out + batch_idx * stride_ot + head_idx * stride_oh + offs_d * stride_od
    tl.store(out_ptr, output)
```

**关键特性**：
- ✅ **零拷贝**：直接从物理块读取
- ✅ **在线计算**：逐块累积 attention
- ✅ **数值稳定**：使用 online softmax 技巧
- ✅ **高效**：充分利用 GPU 并行性

### 2.2 KV Cache 写入操作

KV cache 的写入是**独立的操作**，在 attention 计算之前：

```python
def write_kv_cache(
    key: torch.Tensor,                # [num_tokens, num_kv_heads, head_dim]
    value: torch.Tensor,              # [num_tokens, num_kv_heads, head_dim]
    key_cache: torch.Tensor,          # [num_blocks, block_size, num_kv_heads, head_dim]
    value_cache: torch.Tensor,        # [num_blocks, block_size, num_kv_heads, head_dim]
    slot_mapping: torch.Tensor,       # [num_tokens] - 每个 token 的写入位置
    block_size: int,
) -> None:
    """
    将新计算的 K, V 写入 paged KV cache

    slot_mapping[i] = physical_block_id * block_size + offset_in_block
    """
    num_tokens = key.shape[0]

    for token_idx in range(num_tokens):
        slot_id = slot_mapping[token_idx].item()
        physical_block_id = slot_id // block_size
        offset_in_block = slot_id % block_size

        # 写入 K 和 V
        key_cache[physical_block_id, offset_in_block] = key[token_idx]
        value_cache[physical_block_id, offset_in_block] = value[token_idx]
```

## 三、更新后的实现步骤

### Phase 1: Block Manager 基础设施
（与原计划相同）

### Phase 2: Paged Attention 计算

#### Step 2.1: KV Cache 写入工具
- [ ] **实现** `write_kv_cache()`（PyTorch 版本）
- [ ] **实现** `write_kv_cache_triton()`（Triton 版本，可选）
- [ ] **测试** 写入的正确性

#### Step 2.2: Paged Attention（PyTorch 原生版本）
- [ ] **实现** `paged_attention_naive()`
- [ ] **测试** 与标准 attention 的数值一致性
- [ ] **测试** prefill 和 decode 场景

#### Step 2.3: Paged Attention（Triton 优化版本）
- [ ] **实现** `paged_attention_kernel()`（Triton）
- [ ] **实现** `paged_attention_decode_kernel()`（专门优化 decode）
- [ ] **实现** `paged_attention_prefill_kernel()`（专门优化 prefill）
- [ ] **测试** 性能和正确性
- [ ] **对比** PyTorch 版本验证一致性

### Phase 3-6: 集成到现有系统
（与原计划基本相同，但使用正确的 paged attention 实现）

## 四、关键技术细节

### 4.1 Online Softmax 算法

```python
# 初始化
max_score = -inf
sum_exp = 0
acc = 0

# 对每个新的 score
for score, value in zip(scores, values):
    # 更新 max
    new_max = max(max_score, score)

    # 重新缩放
    rescale = exp(max_score - new_max)
    acc = acc * rescale
    sum_exp = sum_exp * rescale

    # 累积新值
    exp_score = exp(score - new_max)
    acc += exp_score * value
    sum_exp += exp_score
    max_score = new_max

# 最终结果
output = acc / sum_exp
```

**优点**：
- 数值稳定（避免 overflow）
- 只需一次遍历
- 内存高效（不需要存储所有 scores）

### 4.2 Block Table 格式

```python
block_tables: torch.Tensor  # [batch_size, max_num_blocks]

# 例如：
# batch 0: [3, 7, 15, -1, -1]  # 使用 block 3, 7, 15
# batch 1: [2, 8, 9, 10, -1]   # 使用 block 2, 8, 9, 10

# -1 表示未使用的 slot（padding）
```

### 4.3 Slot Mapping 格式

```python
slot_mapping: torch.Tensor  # [num_tokens]

# 例如：
# [48, 49, 50, 128, 129]
#
# token 0 写入 slot 48 = block 3, offset 0  (假设 block_size=16)
# token 1 写入 slot 49 = block 3, offset 1
# token 2 写入 slot 50 = block 3, offset 2
# token 3 写入 slot 128 = block 8, offset 0
# token 4 写入 slot 129 = block 8, offset 1
```

## 五、测试策略

### 5.1 单元测试

1. **KV Cache 写入测试**
   ```python
   def test_write_kv_cache():
       # 写入一些数据
       # 读取验证
       # 测试跨 block 边界
   ```

2. **Paged Attention 正确性测试**
   ```python
   def test_paged_attention_correctness():
       # 对比标准 attention
       # 容忍度 1e-3
   ```

3. **Online Softmax 测试**
   ```python
   def test_online_softmax():
       # 对比标准 softmax
   ```

### 5.2 性能测试

```python
def benchmark_paged_attention():
    # 对比：
    # 1. PyTorch 原生版本
    # 2. Triton 优化版本
    # 3. 标准 attention（连续内存）

    # 测试场景：
    # - 不同 batch size
    # - 不同 sequence length
    # - prefill vs decode
```

## 六、总结

### 关键改进

1. **正确理解 Paged Attention**
   - ❌ 不是先拷贝再计算
   - ✅ 是直接在不连续内存上计算

2. **分阶段实现**
   - Phase 1: PyTorch 原生版本（验证正确性）
   - Phase 2: Triton 优化版本（追求性能）

3. **测试驱动**
   - 每步都有对应测试
   - PyTorch 版本作为 golden reference

感谢指出错误！这次应该是正确的理解了。🙏
