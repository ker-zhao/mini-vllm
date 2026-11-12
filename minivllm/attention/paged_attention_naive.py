"""Paged attention 的 PyTorch 参考实现。

这个文件是 PagedAttention 的**可读版本**：用普通索引和
``scaled_dot_product_attention`` 实现与 Triton 内核完全相同的语义，
既可在 CPU 上跑单测，也可作为 ``paged_attention_triton`` 的数值基准。

两个关键步骤：
1. 把新算出的 K/V 按 ``block_tables`` 写进分页的物理 cache；
2. 按序列从物理 cache 读回完整 K/V，再算 attention。
"""

import torch


def _write_kv_to_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    cu_seqlens: torch.Tensor,
    block_size: int,
) -> None:
    """把新算出的 K/V 逐 token 写进分页 cache。

    每个 token 在序列里的绝对位置 = 该序列的 context_len + 序列内偏移，
    由它算出的逻辑块号再经 ``block_tables`` 翻译成物理块号。

    Args:
        key: [num_tokens, num_kv_heads, head_dim]
        value: 同 key
        key_cache: [num_blocks, block_size, num_kv_heads, head_dim]
        value_cache: 同 key_cache
        block_tables: [batch_size, max_num_blocks]
        context_lens: [batch_size]，写入前的上下文长度
        cu_seqlens: [batch_size + 1]，各序列 token 在 batch 内的起始下标
    """
    for seq_idx in range(block_tables.shape[0]):
        seq_start = int(cu_seqlens[seq_idx].item())
        seq_end = int(cu_seqlens[seq_idx + 1].item())
        context_len = int(context_lens[seq_idx].item())

        for i in range(seq_end - seq_start):
            token_idx = seq_start + i
            position = context_len + i

            logical_block = position // block_size
            offset_in_block = position % block_size
            physical_block = int(block_tables[seq_idx, logical_block].item())

            key_cache[physical_block, offset_in_block] = key[token_idx]
            value_cache[physical_block, offset_in_block] = value[token_idx]


def _read_kv_from_cache(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    context_len: int,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """按序列的 block 表把分散的物理块拼回连续的 K/V。

    Args:
        key_cache: [num_blocks, block_size, num_kv_heads, head_dim]
        value_cache: 同 key_cache
        block_table: [max_num_blocks]，逻辑块 → 物理块
        context_len: 有效 token 数（最后一个 block 可能只填了一部分）

    Returns:
        (key, value)，形状均为 [context_len, num_kv_heads, head_dim]
    """
    num_kv_heads = key_cache.shape[2]
    head_dim = key_cache.shape[3]

    if context_len == 0:
        empty = torch.empty(
            0, num_kv_heads, head_dim, device=key_cache.device, dtype=key_cache.dtype
        )
        return empty, empty.clone()

    key_blocks = []
    value_blocks = []
    for block_idx in range((context_len + block_size - 1) // block_size):
        physical_block_id = int(block_table[block_idx].item())

        block_start = block_idx * block_size
        tokens_in_block = min(block_size, context_len - block_start)

        key_blocks.append(key_cache[physical_block_id, :tokens_in_block])
        value_blocks.append(value_cache[physical_block_id, :tokens_in_block])

    return torch.cat(key_blocks, dim=0), torch.cat(value_blocks, dim=0)


def paged_attention_naive(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    cu_seqlens: torch.Tensor,
    block_size: int,
    scale: float,
) -> torch.Tensor:
    """
    统一的 paged attention 实现（PyTorch 原生版本）.

    支持 prefill（query_len > 1）和 decode（query_len = 1）场景。

    工作流程：
    1. 使用 _write_kv_to_cache() 将新的 K, V 写入 cache
    2. 使用 _read_kv_from_cache() 从 cache 读取完整的 K, V
    3. 如果是 GQA，对 K, V 进行 repeat_interleave（组数由 head 数之比推出）
    4. 计算 attention（使用 torch.nn.functional.scaled_dot_product_attention）
    5. 返回 attention output

    Args:
        query: [num_tokens, num_heads, head_dim]
        key: 新计算的 Key, [num_tokens, num_kv_heads, head_dim]
        value: 新计算的 Value, [num_tokens, num_kv_heads, head_dim]
        key_cache: 物理 key cache, [num_blocks, block_size, num_kv_heads, head_dim]
        value_cache: 物理 value cache, 同上
        block_tables: Block 映射表, [batch_size, max_num_blocks]
        context_lens: 每个序列的上下文长度（写入前）, [batch_size]
        cu_seqlens: 累积序列长度, [batch_size + 1]
        block_size: 每个 block 的 token 数
        scale: Attention scale factor (通常是 1/sqrt(head_dim))

    Returns:
        Attention output, [num_tokens, num_heads, head_dim]
    """
    # 1. 将新的 K, V 写入 cache
    _write_kv_to_cache(
        key, value, key_cache, value_cache, block_tables, context_lens, cu_seqlens, block_size
    )

    # GQA 的重复次数由 Q heads 与 KV heads 之比决定，无需调用方传入
    num_kv_groups = query.shape[1] // key.shape[1]

    outputs = []
    for seq_idx in range(block_tables.shape[0]):
        seq_start = int(cu_seqlens[seq_idx].item())
        seq_end = int(cu_seqlens[seq_idx + 1].item())
        num_query_tokens = seq_end - seq_start
        context_len = int(context_lens[seq_idx].item())

        seq_queries = query[seq_start:seq_end]  # [num_query_tokens, num_heads, head_dim]

        # 2. 从 cache 读取完整的 K, V（包括刚写入的）
        new_context_len = context_len + num_query_tokens
        full_key, full_value = _read_kv_from_cache(
            key_cache,
            value_cache,
            block_table=block_tables[seq_idx],
            context_len=new_context_len,
            block_size=block_size,
        )

        # 3. GQA: 每个 KV head 复制给 num_kv_groups 个 Q head
        if num_kv_groups > 1:
            full_key = full_key.repeat_interleave(num_kv_groups, dim=1)
            full_value = full_value.repeat_interleave(num_kv_groups, dim=1)

        # 4. 转成 SDPA 期望的 [1, num_heads, seq, head_dim]
        q = seq_queries.transpose(0, 1).unsqueeze(0)
        k = full_key.transpose(0, 1).unsqueeze(0)
        v = full_value.transpose(0, 1).unsqueeze(0)

        if num_query_tokens == 1 and context_len > 0:
            # Decode：单个新 token 可以 attend 所有历史 token（含自己）
            attn_output = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, scale=scale, is_causal=False
            )
        elif context_len == 0:
            # 纯 prefill：query 与 key 都从位置 0 开始，用标准 causal mask
            attn_output = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, scale=scale, is_causal=True
            )
        else:
            # prefill 带 context：query 在 [context_len, ...)，key 在 [0, new_context_len)，
            # 需要按全局位置构造 causal mask
            query_positions = torch.arange(
                context_len, context_len + num_query_tokens, device=q.device
            )
            key_positions = torch.arange(new_context_len, device=k.device)
            attn_mask = query_positions[:, None] >= key_positions[None, :]

            attn_output = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, scale=scale
            )

        outputs.append(attn_output.squeeze(0).transpose(0, 1))

    return torch.cat(outputs, dim=0)  # [num_tokens, num_heads, head_dim]
