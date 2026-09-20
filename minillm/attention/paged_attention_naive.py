"""Paged attention computation implementation."""

import torch

from minillm.attention.cache_ops import read_kv_from_cache


def _write_kv_to_cache_naive(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    cu_seqlens: torch.Tensor,
    block_size: int,
) -> None:
    """
    将新计算的 K, V 写入 paged KV cache (naive PyTorch 实现).

    这是一个简单的 PyTorch 实现，用于 paged_attention_naive 函数。

    Args:
        key: 新计算的 key tensor, shape [num_tokens, num_kv_heads, head_dim]
        value: 新计算的 value tensor, shape [num_tokens, num_kv_heads, head_dim]
        key_cache: 物理 key cache, shape [num_blocks, block_size, num_kv_heads, head_dim]
        value_cache: 物理 value cache, shape [num_blocks, block_size, num_kv_heads, head_dim]
        block_tables: Block 映射表, shape [batch_size, max_num_blocks]
        context_lens: 每个序列的上下文长度, shape [batch_size]
        cu_seqlens: 累积序列长度, shape [batch_size + 1]
        block_size: 每个 block 的 token 数
    """
    batch_size = block_tables.shape[0]

    for seq_idx in range(batch_size):
        seq_start = int(cu_seqlens[seq_idx].item())
        seq_end = int(cu_seqlens[seq_idx + 1].item())
        seq_len = seq_end - seq_start
        context_len = int(context_lens[seq_idx].item())

        # 处理当前序列的所有 tokens
        for i in range(seq_len):
            token_idx = seq_start + i
            position = context_len + i

            # 计算逻辑块号和块内偏移
            logical_block = position // block_size
            offset_in_block = position % block_size

            # 通过 block_tables 获取物理块号
            physical_block = int(block_tables[seq_idx, logical_block].item())

            # 写入 K 和 V
            key_cache[physical_block, offset_in_block] = key[token_idx]
            value_cache[physical_block, offset_in_block] = value[token_idx]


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
    num_kv_groups: int = 1,
    write_cache: bool = True,
) -> torch.Tensor:
    """
    统一的 paged attention 实现（PyTorch 原生版本）.

    支持 prefill（query_len > 1）和 decode（query_len = 1）场景。

    工作流程：
    1. (可选) 使用 _write_kv_to_cache_naive() 将新的 K, V 写入 cache
    2. 使用 read_kv_from_cache() 从 cache 读取完整的 K, V
    3. 如果是 GQA，对 K, V 进行 repeat_interleave
    4. 计算 attention（使用 torch.nn.functional.scaled_dot_product_attention）
    5. 返回 attention output

    Args:
        query: Query tensor, shape [num_tokens, num_heads, head_dim]
        key: 新计算的 Key tensor, shape [num_tokens, num_kv_heads, head_dim]
        value: 新计算的 Value tensor, shape [num_tokens, num_kv_heads, head_dim]
        key_cache: 物理 key cache, shape [num_blocks, block_size, num_kv_heads, head_dim]
        value_cache: 物理 value cache, shape [num_blocks, block_size, num_kv_heads, head_dim]
        block_tables: Block 映射表, shape [batch_size, max_num_blocks]
        context_lens: 每个序列的上下文长度, shape [batch_size]
        cu_seqlens: 累积序列长度, shape [batch_size + 1]
        block_size: 每个 block 的 token 数
        scale: Attention scale factor (通常是 1/sqrt(head_dim))
        num_kv_groups: 每个 KV head 对应的 Q heads 数量（用于 GQA）
        write_cache: 是否写入 cache，默认 True。设为 False 时跳过写入步骤，
                     适用于 cache 已由外层统一写入的场景。

    Returns:
        Attention output, shape [num_tokens, num_heads, head_dim]

    Example:
        >>> # Decode 场景
        >>> query = torch.randn(1, 8, 128)  # 1 token, 8 heads
        >>> key = torch.randn(1, 4, 128)    # 1 token, 4 KV heads (GQA)
        >>> value = torch.randn(1, 4, 128)
        >>> key_cache = torch.randn(10, 16, 4, 128)
        >>> value_cache = torch.randn(10, 16, 4, 128)
        >>> block_tables = torch.tensor([[0, 1, 2, -1]])
        >>> context_lens = torch.tensor([35])
        >>> cu_seqlens = torch.tensor([0, 1])  # 1 token
        >>> output = paged_attention_naive(
        ...     query, key, value, key_cache, value_cache,
        ...     block_tables, context_lens, cu_seqlens,
        ...     block_size=16, scale=0.0884, num_kv_groups=2
        ... )
        >>> output.shape
        torch.Size([1, 8, 128])
    """
    # 1. 将新的 K, V 写入 cache（可选）
    if write_cache:
        _write_kv_to_cache_naive(
            key, value, key_cache, value_cache, block_tables, context_lens, cu_seqlens, block_size
        )

    # 2. 逐序列处理
    batch_size = block_tables.shape[0]

    outputs = []

    for seq_idx in range(batch_size):
        seq_start = int(cu_seqlens[seq_idx].item())
        seq_end = int(cu_seqlens[seq_idx + 1].item())
        num_query_tokens = seq_end - seq_start
        context_len = context_lens[seq_idx].item()

        # 当前序列的 queries
        seq_queries = query[seq_start:seq_end]  # [num_query_tokens, num_heads, head_dim]

        # 3. 从 cache 读取完整的 K, V（包括刚写入的）
        # 更新后的 context_len
        new_context_len = int(context_len + num_query_tokens)

        full_key, full_value = read_kv_from_cache(
            key_cache,
            value_cache,
            block_table=block_tables[seq_idx],
            context_len=new_context_len,
            block_size=block_size,
        )
        # full_key: [new_context_len, num_kv_heads, head_dim]
        # full_value: [new_context_len, num_kv_heads, head_dim]

        # 4. GQA: 重复 KV heads
        if num_kv_groups > 1:
            # [new_context_len, num_kv_heads, head_dim] -> [new_context_len, num_heads, head_dim]
            full_key = full_key.repeat_interleave(num_kv_groups, dim=1)
            full_value = full_value.repeat_interleave(num_kv_groups, dim=1)

        # 5. 计算 attention
        # 需要转换为 [batch=1, num_heads, seq_len, head_dim] 格式
        q = seq_queries.transpose(0, 1).unsqueeze(0)  # [1, num_heads, num_query_tokens, head_dim]
        k = full_key.transpose(0, 1).unsqueeze(0)  # [1, num_heads, new_context_len, head_dim]
        v = full_value.transpose(0, 1).unsqueeze(0)  # [1, num_heads, new_context_len, head_dim]

        # 创建 causal mask
        # 关键：需要基于全局位置构建 causal mask
        # Query tokens 在全局位置 [context_len, context_len+num_query_tokens)
        # Key tokens 在全局位置 [0, new_context_len)
        # Mask[i, j] = query_pos[i] >= key_pos[j]

        if num_query_tokens == 1 and context_len > 0:
            # Decode: 单个新token可以attend到所有历史tokens（包括自己）
            attn_output = torch.nn.functional.scaled_dot_product_attention(
                q,
                k,
                v,
                scale=scale,
                is_causal=False,
            )
        elif context_len == 0:
            # Prefill without context: query 和 key 都从位置 0 开始
            # 可以使用标准的 is_causal=True
            attn_output = torch.nn.functional.scaled_dot_product_attention(
                q,
                k,
                v,
                scale=scale,
                is_causal=True,
            )
        else:
            # Prefill with context: 需要自定义 attention mask
            # Query positions: [context_len, context_len+1, ..., context_len+num_query_tokens-1]
            # Key positions: [0, 1, ..., new_context_len-1]
            query_positions = torch.arange(
                context_len, context_len + num_query_tokens, device=q.device
            )
            key_positions = torch.arange(new_context_len, device=k.device)

            # Causal mask: query_pos >= key_pos
            # Shape: [num_query_tokens, new_context_len]
            attn_mask = query_positions[:, None] >= key_positions[None, :]

            # PyTorch SDPA 需要 bool mask，True 表示可以 attend
            attn_output = torch.nn.functional.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                scale=scale,
            )
        # attn_output: [1, num_heads, num_query_tokens, head_dim]

        # 转回 [num_query_tokens, num_heads, head_dim]
        attn_output = attn_output.squeeze(0).transpose(0, 1)

        outputs.append(attn_output)

    # 6. 拼接所有序列的输出
    return torch.cat(outputs, dim=0)  # [num_tokens, num_heads, head_dim]
