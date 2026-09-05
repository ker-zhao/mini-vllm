"""Triton kernel implementation of paged attention."""

import torch

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:
    TRITON_AVAILABLE = False
    triton = None
    tl = None


# ============================================================================
# KV Cache 写入 Kernel
# ============================================================================

if TRITON_AVAILABLE:

    @triton.jit
    def _write_kv_kernel(
        key_ptr,  # [num_tokens, num_kv_heads, head_dim]
        value_ptr,  # [num_tokens, num_kv_heads, head_dim]
        key_cache_ptr,  # [num_blocks, block_size, num_kv_heads, head_dim]
        value_cache_ptr,  # [num_blocks, block_size, num_kv_heads, head_dim]
        slot_mapping_ptr,  # [num_tokens]
        num_tokens: tl.constexpr,
        num_kv_heads: tl.constexpr,
        head_dim: tl.constexpr,
        block_size: tl.constexpr,
        stride_key_token,
        stride_key_head,
        stride_value_token,
        stride_value_head,
        stride_cache_block,
        stride_cache_slot,
        stride_cache_head,
    ):
        """
        将新计算的 K, V 写入 paged KV cache.

        Grid: (num_tokens, num_kv_heads)
        """
        token_idx = tl.program_id(0)
        head_idx = tl.program_id(1)

        if token_idx >= num_tokens or head_idx >= num_kv_heads:
            return

        # 读取 slot_mapping
        slot_id = tl.load(slot_mapping_ptr + token_idx)
        physical_block_id = slot_id // block_size
        offset_in_block = slot_id % block_size

        # 读取 key 和 value
        offs_d = tl.arange(0, head_dim)
        key_offs = token_idx * stride_key_token + head_idx * stride_key_head + offs_d
        value_offs = token_idx * stride_value_token + head_idx * stride_value_head + offs_d

        key_data = tl.load(key_ptr + key_offs, mask=offs_d < head_dim, other=0.0)
        value_data = tl.load(value_ptr + value_offs, mask=offs_d < head_dim, other=0.0)

        # 写入 cache
        cache_offs = (
            physical_block_id * stride_cache_block
            + offset_in_block * stride_cache_slot
            + head_idx * stride_cache_head
            + offs_d
        )

        tl.store(key_cache_ptr + cache_offs, key_data, mask=offs_d < head_dim)
        tl.store(value_cache_ptr + cache_offs, value_data, mask=offs_d < head_dim)


# ============================================================================
# Paged Attention Decode Kernel (单个 token 的 attention)
# ============================================================================

if TRITON_AVAILABLE:

    @triton.jit
    def _paged_attention_decode_kernel(
        query_ptr,  # [num_tokens, num_heads, head_dim]
        key_cache_ptr,  # [num_blocks, block_size, num_kv_heads, head_dim]
        value_cache_ptr,  # [num_blocks, block_size, num_kv_heads, head_dim]
        output_ptr,  # [num_tokens, num_heads, head_dim]
        block_tables_ptr,  # [batch_size, max_num_blocks]
        context_lens_ptr,  # [batch_size]
        scale,
        stride_q_token,
        stride_q_head,
        stride_cache_block,
        stride_cache_slot,
        stride_cache_head,
        stride_o_token,
        stride_o_head,
        stride_bt_batch,
        stride_bt_block,
        num_heads: tl.constexpr,
        num_kv_heads: tl.constexpr,
        head_dim: tl.constexpr,
        block_size: tl.constexpr,
        block_n: tl.constexpr,  # 每次处理的 KV tokens 数量
        max_num_blocks: tl.constexpr,
    ):
        """
        Paged Attention Decode Kernel (针对单个 query token).

        使用 online softmax 算法逐 block 计算 attention.

        Grid: (batch_size, num_heads)
        """
        batch_idx = tl.program_id(0)
        head_idx = tl.program_id(1)

        # 计算 KV head index (for GQA)
        num_kv_groups = num_heads // num_kv_heads
        kv_head_idx = head_idx // num_kv_groups

        # 读取 context length (加1因为我们刚写入了新token)
        context_len = tl.load(context_lens_ptr + batch_idx) + 1

        # token_idx = batch_idx (decode 时每个 batch 只有 1 个 token)
        token_idx = batch_idx

        # 读取 query
        offs_d = tl.arange(0, head_dim)
        q_offs = token_idx * stride_q_token + head_idx * stride_q_head + offs_d
        q = tl.load(query_ptr + q_offs, mask=offs_d < head_dim, other=0.0)

        # Online softmax 初始化
        m_i = float("-inf")  # max score
        l_i = 0.0  # sum of exp(score - max)
        acc = tl.zeros([head_dim], dtype=tl.float32)  # accumulated output

        # 遍历所有可能的 blocks (使用静态上限)
        for block_idx in range(max_num_blocks):
            # 读取 physical block id
            block_table_offs = batch_idx * stride_bt_batch + block_idx * stride_bt_block
            physical_block_id = tl.load(block_tables_ptr + block_table_offs)

            # 检查是否是有效的 block
            block_valid = physical_block_id >= 0

            # 当前 block 的有效 token 数
            block_start = block_idx * block_size
            block_end = tl.minimum(block_start + block_size, context_len)
            block_has_tokens = block_start < context_len

            # 只处理有效且有tokens的blocks
            should_process = block_valid & block_has_tokens

            # 遍历 block 中的所有 tokens (按 block_n 分块)
            for n_start in range(0, block_size, block_n):
                offs_n = n_start + tl.arange(0, block_n)

                # 计算全局 token position
                token_positions = block_start + offs_n
                mask = (token_positions < block_end) & should_process

                # 读取 K: [BLOCK_N, head_dim]
                k_offs = (
                    physical_block_id * stride_cache_block
                    + offs_n[:, None] * stride_cache_slot
                    + kv_head_idx * stride_cache_head
                    + offs_d[None, :]
                )
                k = tl.load(
                    key_cache_ptr + k_offs,
                    mask=mask[:, None] & (offs_d[None, :] < head_dim),
                    other=0.0,
                )

                # 计算 attention scores: Q @ K^T
                # q: [head_dim], k: [BLOCK_N, head_dim]
                qk = tl.sum(q[None, :] * k, axis=1) * scale  # [BLOCK_N]
                qk = tl.where(mask, qk, float("-inf"))

                # Online softmax 更新 (参考 vLLM 实现)
                n_e_max = tl.maximum(tl.max(qk, 0), m_i)
                re_scale = tl.exp(m_i - n_e_max)
                p = tl.exp(qk - n_e_max)

                # 读取 V: [BLOCK_N, head_dim]
                v_offs = (
                    physical_block_id * stride_cache_block
                    + offs_n[:, None] * stride_cache_slot
                    + kv_head_idx * stride_cache_head
                    + offs_d[None, :]
                )
                v = tl.load(
                    value_cache_ptr + v_offs,
                    mask=mask[:, None] & (offs_d[None, :] < head_dim),
                    other=0.0,
                )

                # 更新累积输出 (先缩放旧的，再加新的)
                acc = acc * re_scale + tl.sum(p[:, None] * v, axis=0)

                # 更新累积和
                l_i = l_i * re_scale + tl.sum(p, 0)

                # 更新 max
                m_i = n_e_max

        # 最终归一化
        acc = acc / l_i

        # 写入输出
        o_offs = token_idx * stride_o_token + head_idx * stride_o_head + offs_d
        tl.store(output_ptr + o_offs, acc, mask=offs_d < head_dim)


# ============================================================================
# Python 包装函数
# ============================================================================


def write_kv_to_cache_triton(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_size: int,
) -> None:
    """
    Triton kernel 版本的 KV cache 写入.

    Args:
        key: [num_tokens, num_kv_heads, head_dim]
        value: [num_tokens, num_kv_heads, head_dim]
        key_cache: [num_blocks, block_size, num_kv_heads, head_dim]
        value_cache: [num_blocks, block_size, num_kv_heads, head_dim]
        slot_mapping: [num_tokens]
        block_size: int
    """
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available")

    num_tokens, num_kv_heads, head_dim = key.shape

    # Launch kernel
    grid = (num_tokens, num_kv_heads)

    _write_kv_kernel[grid](
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        num_tokens=num_tokens,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        block_size=block_size,
        stride_key_token=key.stride(0),
        stride_key_head=key.stride(1),
        stride_value_token=value.stride(0),
        stride_value_head=value.stride(1),
        stride_cache_block=key_cache.stride(0),
        stride_cache_slot=key_cache.stride(1),
        stride_cache_head=key_cache.stride(2),
    )


def paged_attention_triton(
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
    Triton kernel 实现的 Paged Attention.

    这是一个高性能的 zero-copy 实现，直接从分页的物理内存中读取 KV cache。

    Args:
        query: [num_tokens, num_heads, head_dim]
        key: [num_tokens, num_kv_heads, head_dim]
        value: [num_tokens, num_kv_heads, head_dim]
        key_cache: [num_blocks, block_size, num_kv_heads, head_dim]
        value_cache: [num_blocks, block_size, num_kv_heads, head_dim]
        block_tables: [batch_size, max_num_blocks]
        context_lens: [batch_size]
        slot_mapping: [num_tokens]
        block_size: int
        scale: float (通常是 1/sqrt(head_dim))
        num_kv_groups: int (GQA group数，num_heads // num_kv_heads)

    Returns:
        output: [num_tokens, num_heads, head_dim]
    """
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available")

    num_tokens, num_heads, head_dim = query.shape
    num_kv_heads = key.shape[1]
    batch_size = block_tables.shape[0]

    # 1. 写入新的 K, V 到 cache
    write_kv_to_cache_triton(key, value, key_cache, value_cache, slot_mapping, block_size)

    # 2. 分配输出
    output = torch.empty_like(query)

    # 3. 检测是 decode 还是 prefill
    # Decode: 每个 batch 只有 1 个 token
    # Prefill: 可能有多个 tokens
    is_decode = num_tokens == batch_size

    if is_decode:
        # Decode 路径：使用优化的 decode kernel
        BLOCK_N = 16  # 每次处理 16 个 KV tokens
        max_num_blocks = block_tables.shape[1]  # max_num_blocks from block_tables shape

        grid = (batch_size, num_heads)

        _paged_attention_decode_kernel[grid](
            query,
            key_cache,
            value_cache,
            output,
            block_tables,
            context_lens,
            scale,
            stride_q_token=query.stride(0),
            stride_q_head=query.stride(1),
            stride_cache_block=key_cache.stride(0),
            stride_cache_slot=key_cache.stride(1),
            stride_cache_head=key_cache.stride(2),
            stride_o_token=output.stride(0),
            stride_o_head=output.stride(1),
            stride_bt_batch=block_tables.stride(0),
            stride_bt_block=block_tables.stride(1),
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            block_size=block_size,
            BLOCK_N=BLOCK_N,
            max_num_blocks=max_num_blocks,
        )
    else:
        # Prefill 路径：暂时回退到 naive 实现
        # TODO: 实现 Triton prefill kernel
        from minillm.attention.paged_attention import paged_attention_naive

        return paged_attention_naive(
            query,
            key,
            value,
            key_cache,
            value_cache,
            block_tables,
            context_lens,
            slot_mapping,
            block_size,
            scale,
            num_kv_groups,
        )

    return output
