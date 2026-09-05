"""Paged attention computation implementation."""

import torch

from minillm.attention.cache_ops import read_kv_from_cache, write_kv_to_cache


def paged_attention_naive(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_size: int,
    scale: float,
    num_kv_groups: int = 1,
) -> torch.Tensor:
    """
    统一的 paged attention 实现（PyTorch 原生版本）.

    支持 prefill（query_len > 1）和 decode（query_len = 1）场景。

    工作流程：
    1. 使用 write_kv_to_cache() 将新的 K, V 写入 cache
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
        slot_mapping: 新 token 的写入位置, shape [num_tokens]
        block_size: 每个 block 的 token 数
        scale: Attention scale factor (通常是 1/sqrt(head_dim))
        num_kv_groups: 每个 KV head 对应的 Q heads 数量（用于 GQA）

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
        >>> slot_mapping = torch.tensor([35])
        >>> output = paged_attention_naive(
        ...     query, key, value, key_cache, value_cache,
        ...     block_tables, context_lens, slot_mapping,
        ...     block_size=16, scale=0.0884, num_kv_groups=2
        ... )
        >>> output.shape
        torch.Size([1, 8, 128])
    """
    # 1. 将新的 K, V 写入 cache
    write_kv_to_cache(key, value, key_cache, value_cache, slot_mapping, block_size)

    # 2. 逐序列处理
    batch_size = block_tables.shape[0]

    # 检测是否是decode场景（每个batch一个token）
    is_decode = query.shape[0] == batch_size

    outputs = []
    query_idx = 0

    for batch_idx in range(batch_size):
        context_len = context_lens[batch_idx].item()

        # 计算当前序列有多少个 query tokens
        if is_decode:
            # Decode: 每个序列1个token
            num_query_tokens = 1
        else:
            # Prefill: 需要根据slot_mapping推断
            if batch_idx < batch_size - 1:
                # 查找下一个序列的起始位置
                next_context_len = context_lens[batch_idx + 1].item()
                # 下一个序列的第一个slot应该是其context_len
                try:
                    next_slot_start = slot_mapping[query_idx:].tolist().index(next_context_len)
                    num_query_tokens = next_slot_start
                except ValueError:
                    # 如果找不到，可能是最后一个序列
                    num_query_tokens = query.shape[0] - query_idx
            else:
                # 最后一个序列：剩余所有 tokens
                num_query_tokens = query.shape[0] - query_idx

        # 当前序列的 queries
        seq_queries = query[
            query_idx : query_idx + num_query_tokens
        ]  # [num_query_tokens, num_heads, head_dim]
        query_idx += num_query_tokens

        # 3. 从 cache 读取完整的 K, V（包括刚写入的）
        # 更新后的 context_len
        new_context_len = int(context_len + num_query_tokens)

        full_key, full_value = read_kv_from_cache(
            key_cache,
            value_cache,
            block_table=block_tables[batch_idx],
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
        # 对于 decode: query tokens 在位置 [context_len, context_len+num_query_tokens)
        # 可以 attend 到位置 [0, context_len+num_query_tokens) 中 <= 自己位置的所有tokens
        # 对于 prefill: query tokens 在位置 [0, num_query_tokens)
        # 可以 attend 到 <= 自己位置的所有tokens
        if num_query_tokens == 1 and context_len > 0:
            # Decode: 单个新token可以attend到所有历史tokens（包括自己）
            attn_output = torch.nn.functional.scaled_dot_product_attention(
                q,
                k,
                v,
                scale=scale,
                is_causal=False,
            )
        else:
            # Prefill: 使用标准的causal mask
            attn_output = torch.nn.functional.scaled_dot_product_attention(
                q,
                k,
                v,
                scale=scale,
                is_causal=True,
            )
        # attn_output: [1, num_heads, num_query_tokens, head_dim]

        # 转回 [num_query_tokens, num_heads, head_dim]
        attn_output = attn_output.squeeze(0).transpose(0, 1)

        outputs.append(attn_output)

    # 6. 拼接所有序列的输出
    return torch.cat(outputs, dim=0)  # [num_tokens, num_heads, head_dim]
