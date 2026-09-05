"""Adapter layer for unified_attention to work with miniLLM's paged attention interface."""

import torch

from minillm.attention.cache_ops import write_kv_to_cache
from minillm.attention.triton_unified_attention import unified_attention

try:
    import triton

    TRITON_AVAILABLE = True
except ImportError:
    TRITON_AVAILABLE = False
    triton = None


def paged_attention_triton_unified(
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
    seq_threshold_3d: int = 8,
    num_par_softmax_segments: int = 16,
) -> torch.Tensor:
    """
    Unified Triton paged attention implementation supporting both prefill and decode.

    使用 vLLM 的 unified_attention kernel，自动处理 prefill 和 decode 场景。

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
        seq_threshold_3D: 3D kernel 的序列数阈值
        num_par_softmax_segments: 3D kernel 的并行 softmax 段数

    Returns:
        Attention output, shape [num_tokens, num_heads, head_dim]
    """
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available")

    # 1. 将新的 K, V 写入 cache
    write_kv_to_cache(key, value, key_cache, value_cache, slot_mapping, block_size)

    # 2. 准备 unified_attention 需要的参数
    num_tokens, num_heads, head_dim = query.shape
    batch_size = block_tables.shape[0]

    # 构造 cu_seqlens_q (cumulative sequence lengths for queries)
    # 检测是 decode 还是 prefill
    is_decode = num_tokens == batch_size

    if is_decode:
        # Decode: 每个序列 1 个 query token
        # cu_seqlens_q: [0, 1, 2, 3, ..., batch_size]
        cu_seqlens_q = torch.arange(batch_size + 1, dtype=torch.int32, device=query.device)
        max_seqlen_q = 1
    else:
        # Prefill: 需要根据 slot_mapping 推断每个序列的 query token 数
        # 简单策略：假设 tokens 按序列顺序排列
        cu_seqlens_q = torch.zeros(batch_size + 1, dtype=torch.int32, device=query.device)
        token_idx = 0
        for seq_idx in range(batch_size):
            cu_seqlens_q[seq_idx] = token_idx
            # 计算当前序列的 token 数
            # 通过查找下一个序列的起始 slot 来确定
            if seq_idx < batch_size - 1:
                next_context_len = context_lens[seq_idx + 1].item()
                # 找到下一个序列的第一个 slot
                try:
                    next_slot_start_idx = slot_mapping[token_idx:].tolist().index(next_context_len)
                    num_query_tokens = next_slot_start_idx
                except ValueError:
                    # 找不到，可能是最后一个序列
                    num_query_tokens = num_tokens - token_idx
            else:
                # 最后一个序列
                num_query_tokens = num_tokens - token_idx

            token_idx += num_query_tokens

        cu_seqlens_q[batch_size] = num_tokens
        max_seqlen_q = int((cu_seqlens_q[1:] - cu_seqlens_q[:-1]).max().item())

    # seqused_k: 更新后的序列长度（包括新写入的 tokens）
    # 对于 decode: context_len + 1
    # 对于 prefill: context_len + num_query_tokens
    seqused_k = torch.zeros(batch_size, dtype=torch.int32, device=query.device)
    for seq_idx in range(batch_size):
        num_query_tokens = int(cu_seqlens_q[seq_idx + 1].item() - cu_seqlens_q[seq_idx].item())
        seqused_k[seq_idx] = context_lens[seq_idx] + num_query_tokens

    max_seqlen_k = int(seqused_k.max().item())

    # 3. 分配输出 tensor
    output = torch.empty_like(query)

    # 4. 准备 3D kernel 的 buffers（如果需要）
    if batch_size <= seq_threshold_3d and is_decode:
        # 使用 3D kernel
        head_size_padded = triton.next_power_of_2(head_dim)
        softmax_segm_output = torch.empty(
            (batch_size, num_heads, num_par_softmax_segments, head_size_padded),
            dtype=torch.float32,
            device=query.device,
        )
        softmax_segm_max = torch.empty(
            (batch_size, num_heads, num_par_softmax_segments),
            dtype=torch.float32,
            device=query.device,
        )
        softmax_segm_expsum = torch.empty(
            (batch_size, num_heads, num_par_softmax_segments),
            dtype=torch.float32,
            device=query.device,
        )
    else:
        # 使用 2D kernel (prefill or large batch)
        softmax_segm_output = None
        softmax_segm_max = None
        softmax_segm_expsum = None

    # 5. 调用 unified_attention
    unified_attention(
        q=query,
        k_cache=key_cache,
        v_cache=value_cache,
        out=output,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=max_seqlen_q,
        seqused_k=seqused_k,
        max_seqlen_k=max_seqlen_k,
        softmax_scale=scale,
        causal=True,
        window_size=(-1, 0),  # No sliding window by default
        block_table=block_tables,
        softcap=0.0,
        seq_threshold_3d=seq_threshold_3d if is_decode else None,
        num_par_softmax_segments=num_par_softmax_segments if is_decode else None,
        softmax_segm_output=softmax_segm_output,
        softmax_segm_max=softmax_segm_max,
        softmax_segm_expsum=softmax_segm_expsum,
        alibi_slopes=None,
        qq_bias=None,
        sinks=None,
        mm_prefix_range=None,
    )

    return output
