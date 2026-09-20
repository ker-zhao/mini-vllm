"""KV cache operations for paged attention."""

import torch


def read_kv_from_cache(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    context_len: int,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    从 paged KV cache 读取完整的 K, V.

    Args:
        key_cache: 物理 key cache, shape [num_blocks, block_size, num_kv_heads, head_dim]
        value_cache: 物理 value cache, shape [num_blocks, block_size, num_kv_heads, head_dim]
        block_table: 逻辑到物理的 block 映射, shape [max_num_blocks]
        context_len: 上下文长度（有效 token 数）
        block_size: 每个 block 的 token 数

    Returns:
        (key, value) tuple:
            key: shape [context_len, num_kv_heads, head_dim]
            value: shape [context_len, num_kv_heads, head_dim]

    Example:
        >>> key_cache = torch.randn(10, 16, 8, 128)
        >>> value_cache = torch.randn(10, 16, 8, 128)
        >>> block_table = torch.tensor([3, 7, 15, -1, -1])  # 使用 block 3, 7, 15
        >>> key, value = read_kv_from_cache(key_cache, value_cache, block_table, 35, 16)
        >>> key.shape
        torch.Size([35, 8, 128])
    """
    # Handle empty context
    if context_len == 0:
        num_kv_heads = key_cache.shape[2]
        head_dim = key_cache.shape[3]
        device = key_cache.device
        dtype = key_cache.dtype
        empty_key = torch.empty(0, num_kv_heads, head_dim, device=device, dtype=dtype)
        empty_value = torch.empty(0, num_kv_heads, head_dim, device=device, dtype=dtype)
        return empty_key, empty_value

    num_blocks_needed = (context_len + block_size - 1) // block_size

    # 收集所有 blocks 的 K, V
    key_list = []
    value_list = []

    for block_idx in range(num_blocks_needed):
        physical_block_id = int(block_table[block_idx].item())

        # 当前 block 的有效 token 数
        block_start = block_idx * block_size
        block_end = min(block_start + block_size, context_len)
        tokens_in_block = block_end - block_start

        # 从物理块读取
        k_block = key_cache[physical_block_id, :tokens_in_block]  # [tokens, num_kv_heads, head_dim]
        v_block = value_cache[physical_block_id, :tokens_in_block]

        key_list.append(k_block)
        value_list.append(v_block)

    # 拼接
    key = torch.cat(key_list, dim=0)  # [context_len, num_kv_heads, head_dim]
    value = torch.cat(value_list, dim=0)

    return key, value
