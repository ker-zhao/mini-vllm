"""Triton kernel implementation of paged attention."""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# ============================================================================
# KV Cache 写入 Kernel
# ============================================================================


@triton.jit
def _binary_search_sequence(cu_seqlens_ptr, token_idx: tl.int32, batch_size) -> tl.int32:
    """
    在 cu_seqlens 中二分查找 token_idx 属于哪个序列。

    返回 seq_idx，满足：cu_seqlens[seq_idx] <= token_idx < cu_seqlens[seq_idx+1]

    Args:
        cu_seqlens_ptr: 指向 cu_seqlens 数组的指针，shape [batch_size + 1]
        token_idx: 要查找的 token 索引
        batch_size: batch 大小

    Returns:
        seq_idx: token_idx 所属的序列索引
    """
    # 使用线性查找而不是二分查找（更适合 Triton）
    # 对于小的 batch_size，线性查找的性能开销可以接受
    seq_idx = 0
    for i in range(batch_size):
        seq_start = tl.load(cu_seqlens_ptr + i)
        seq_end = tl.load(cu_seqlens_ptr + i + 1)
        if token_idx >= seq_start and token_idx < seq_end:
            seq_idx = i

    return seq_idx


@triton.jit(do_not_specialize=["num_tokens", "batch_size", "stride_bt_batch"])
def _write_kv_kernel(
    key_ptr,  # [num_tokens, num_kv_heads, head_dim]
    value_ptr,  # [num_tokens, num_kv_heads, head_dim]
    key_cache_ptr,  # [num_blocks, block_size, num_kv_heads, head_dim]
    value_cache_ptr,  # [num_blocks, block_size, num_kv_heads, head_dim]
    cu_seqlens_ptr,  # [batch_size + 1]
    context_lens_ptr,  # [batch_size]
    block_tables_ptr,  # [batch_size, max_num_blocks]
    num_tokens,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    block_size: tl.constexpr,
    batch_size,
    stride_key_token,
    stride_key_head,
    stride_value_token,
    stride_value_head,
    stride_cache_block,
    stride_cache_slot,
    stride_cache_head,
    stride_bt_batch,
    stride_bt_block,
):
    """
    将新计算的 K, V 写入 paged KV cache.

    使用 cu_seqlens 和 context_lens 来确定写入位置，不再依赖 slot_mapping。

    Grid: (num_tokens, num_kv_heads)
    """
    token_idx = tl.program_id(0)
    head_idx = tl.program_id(1)

    if token_idx >= num_tokens or head_idx >= num_kv_heads:
        return

    # 1. 二分查找：找到 token_idx 属于哪个序列
    seq_idx = _binary_search_sequence(cu_seqlens_ptr, token_idx, batch_size)

    # 2. 计算 token 在该序列内的偏移
    seq_start = tl.load(cu_seqlens_ptr + seq_idx)
    token_offset_in_seq = token_idx - seq_start

    # 3. 读取该序列的 context_len（写入前的长度）
    context_len = tl.load(context_lens_ptr + seq_idx)

    # 4. 计算写入位置（在完整序列中的位置）
    position_in_seq = context_len + token_offset_in_seq

    # 5. 根据 position 找到逻辑 block 索引和 offset
    logical_block_idx = position_in_seq // block_size
    offset_in_block = position_in_seq % block_size

    # 6. 读取物理 block id
    block_table_offs = seq_idx * stride_bt_batch + logical_block_idx * stride_bt_block
    physical_block_id = tl.load(block_tables_ptr + block_table_offs)

    # 7. 读取 key 和 value
    offs_d = tl.arange(0, head_dim)
    key_offs = token_idx * stride_key_token + head_idx * stride_key_head + offs_d
    value_offs = token_idx * stride_value_token + head_idx * stride_value_head + offs_d

    key_data = tl.load(key_ptr + key_offs, mask=offs_d < head_dim, other=0.0)
    value_data = tl.load(value_ptr + value_offs, mask=offs_d < head_dim, other=0.0)

    # 8. 写入 cache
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


@triton.jit(do_not_specialize=["stride_bt_batch", "batch_offset"])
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
    include_current: tl.constexpr,
    batch_offset,
):
    """
    Paged Attention Decode Kernel (针对单个 query token).

    使用 online softmax 算法逐 block 计算 attention.
    每次处理一个完整的物理块（block_size 个 tokens）。

    Grid: (batch_size, num_heads)
    """
    batch_idx = tl.program_id(0) + batch_offset
    head_idx = tl.program_id(1)

    # 计算 KV head index (for GQA)
    num_kv_groups = num_heads // num_kv_heads
    kv_head_idx = head_idx // num_kv_groups

    # 读取 context length。生产路径传入写入前的长度，这里补上刚写入的新 token；
    # 直接调用底层 wrapper 的测试可以传写入后的长度。
    context_len = tl.load(context_lens_ptr + batch_idx)
    if not include_current:
        context_len = context_len + 1

    # decode 时每个序列只有 1 个 query token，token 下标等于序列下标
    token_idx = batch_idx

    # 读取 query
    offs_d = tl.arange(0, head_dim)
    q_offs = token_idx * stride_q_token + head_idx * stride_q_head + offs_d
    q = tl.load(query_ptr + q_offs, mask=offs_d < head_dim, other=0.0)

    # Online softmax 初始化
    m_i = float("-inf")  # max score
    l_i = 0.0  # sum of exp(score - max)
    acc = tl.zeros([head_dim], dtype=tl.float32)  # accumulated output

    # 用于索引 KV cache 的偏移（一次读取整个 block）
    offs_n = tl.arange(0, block_size)  # [block_size]

    # 只遍历实际需要的逻辑块；短序列不再陪跑同批最长序列的块数。
    num_logical_blocks = tl.cdiv(context_len, block_size)
    for block_idx in range(num_logical_blocks):
        # 读取 physical block id
        block_table_offs = batch_idx * stride_bt_batch + block_idx * stride_bt_block
        physical_block_id = tl.load(block_tables_ptr + block_table_offs)

        # 检查是否是有效的 block
        block_valid = physical_block_id >= 0

        # 当前 block 的起始位置
        block_start = block_idx * block_size
        block_has_tokens = block_start < context_len

        # 只处理有效且有tokens的blocks
        should_process = block_valid & block_has_tokens

        # 当 should_process 为 False 时，设置 safe_physical_block_id 为 0 避免非法访问
        safe_physical_block_id = tl.where(should_process, physical_block_id, 0)

        # 计算当前 block 中每个 token 的全局位置
        token_positions = block_start + offs_n  # [block_size]

        # 判断哪些 tokens 是有效的
        tokens_valid = token_positions < context_len
        mask = tokens_valid & should_process  # [block_size]

        # 一次性读取整个 block 的 K: [block_size, head_dim]
        k_offs = (
            safe_physical_block_id * stride_cache_block
            + offs_n[:, None] * stride_cache_slot
            + kv_head_idx * stride_cache_head
            + offs_d[None, :]
        )
        k = tl.load(
            key_cache_ptr + k_offs,
            mask=mask[:, None] & (offs_d[None, :] < head_dim),
            other=0.0,
        )  # [block_size, head_dim]

        # 计算 attention scores: Q @ K^T
        # q: [head_dim], k: [block_size, head_dim]
        qk = tl.sum(q[None, :] * k, axis=1) * scale  # [block_size]
        qk = tl.where(mask, qk, float("-inf"))

        # Online softmax 更新
        n_e_max = tl.maximum(tl.max(qk, 0), m_i)
        re_scale = tl.exp(m_i - n_e_max)
        p = tl.exp(qk - n_e_max)  # [block_size]

        # 一次性读取整个 block 的 V: [block_size, head_dim]
        v_offs = (
            safe_physical_block_id * stride_cache_block
            + offs_n[:, None] * stride_cache_slot
            + kv_head_idx * stride_cache_head
            + offs_d[None, :]
        )
        v = tl.load(
            value_cache_ptr + v_offs,
            mask=mask[:, None] & (offs_d[None, :] < head_dim),
            other=0.0,
        )  # [block_size, head_dim]

        # 更新累积输出 (先缩放旧的，再加新的)
        acc = acc * re_scale + tl.sum(p[:, None] * v, axis=0)  # [head_dim]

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
# Paged Attention Prefill Kernel (多个 query tokens 的 attention)
# ============================================================================


@triton.jit(do_not_specialize=["stride_bt_batch", "batch_offset"])
def _paged_attention_prefill_kernel(
    query_ptr,  # [num_tokens, num_heads, head_dim]
    key_cache_ptr,  # [num_blocks, block_size, num_kv_heads, head_dim]
    value_cache_ptr,  # [num_blocks, block_size, num_kv_heads, head_dim]
    output_ptr,  # [num_tokens, num_heads, head_dim]
    block_tables_ptr,  # [batch_size, max_num_blocks]
    cu_seqlens_ptr,  # [batch_size + 1]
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
    block_m: tl.constexpr,  # 每次处理的 query tokens 数量
    batch_offset,
):
    """
    Paged Attention Prefill Kernel (处理多个 query tokens).

    使用 online softmax 算法，每个 program 处理 BLOCK_M 个 query tokens。
    从 paged KV cache 中按物理块读取数据，支持 causal attention。

    优化设计：
    - 每次读取一个完整的物理块（block_size 个 tokens）
    - 只需一层循环遍历逻辑块，无需逐个 token 读取
    - 充分利用向量化加载操作

    Grid: (batch_size, num_heads, cdiv(max_seq_len, BLOCK_M))
    """
    # 获取当前 program 的索引
    batch_idx = tl.program_id(0) + batch_offset  # 序列索引
    head_idx = tl.program_id(1)  # head 索引
    block_m_idx = tl.program_id(2)  # query block 索引

    # 计算 KV head index (for GQA)
    num_kv_groups = num_heads // num_kv_heads
    kv_head_idx = head_idx // num_kv_groups

    # 读取当前序列的信息
    seq_start = tl.load(cu_seqlens_ptr + batch_idx)
    seq_end = tl.load(cu_seqlens_ptr + batch_idx + 1)
    seq_len = seq_end - seq_start  # 当前序列的新 token 数量
    context_len = tl.load(context_lens_ptr + batch_idx)  # 写入前的长度
    total_len = context_len + seq_len  # 写入后的总长度

    # 计算当前 block 的 query token 范围。grid 的 z 维按同批最长 prompt
    # 分配，短序列的尾部 query block 直接退出，避免空读 KV。
    query_block_start = block_m_idx * block_m
    if query_block_start >= seq_len:
        return
    offs_m = query_block_start + tl.arange(0, block_m)  # 在序列内的相对位置
    offs_d = tl.arange(0, head_dim)

    # Query token 的全局位置（在完整序列中）
    query_positions = context_len + offs_m  # [BLOCK_M]

    # 判断哪些 query tokens 是有效的
    query_valid = offs_m < seq_len

    # 加载 query tokens: [BLOCK_M, head_dim]
    q_offs = (
        (seq_start + offs_m[:, None]) * stride_q_token + head_idx * stride_q_head + offs_d[None, :]
    )
    q = tl.load(
        query_ptr + q_offs,
        mask=query_valid[:, None] & (offs_d[None, :] < head_dim),
        other=0.0,
    )

    # Online softmax 初始化（累加器使用 fp32 保证数值稳定性）
    m_i = tl.zeros([block_m], dtype=tl.float32) - float("inf")  # max score
    l_i = tl.zeros([block_m], dtype=tl.float32)  # sum of exp(score - max)
    acc = tl.zeros([block_m, head_dim], dtype=tl.float32)  # accumulated output

    # Causal attention 只需要看到当前 query tile 的最后一个位置之前的 KV。
    # 对靠前的 query block 提前结束，避免读完整段 prompt 的 KV。
    query_block_end = tl.minimum(query_block_start + block_m, seq_len)
    kv_needed = tl.minimum(total_len, context_len + query_block_end)
    num_logical_blocks = tl.cdiv(kv_needed, block_size)

    # 用于索引 KV cache 的偏移
    offs_n = tl.arange(0, block_size)  # [block_size]

    # 遍历实际需要的逻辑块
    for logical_block_idx in range(num_logical_blocks):
        # 读取物理块 ID
        block_table_offs = batch_idx * stride_bt_batch + logical_block_idx * stride_bt_block
        physical_block_id = tl.load(block_tables_ptr + block_table_offs)

        # 物理块有效才处理
        should_process = physical_block_id >= 0

        # 当 should_process 为 False 时，将 physical_block_id 设为 0 避免非法访问
        # 反正后续会被 mask 掉
        safe_physical_block_id = tl.where(should_process, physical_block_id, 0)

        # 当前逻辑块对应的全局 token 位置范围
        kv_block_start = logical_block_idx * block_size
        kv_positions = kv_block_start + offs_n  # [block_size]

        # 判断哪些 KV tokens 是有效的
        kv_valid = kv_positions < total_len

        # Causal mask: query_pos >= kv_pos
        # [BLOCK_M, block_size]
        causal_mask = query_positions[:, None] >= kv_positions[None, :]
        mask = causal_mask & kv_valid[None, :] & query_valid[:, None] & should_process

        # 从 paged cache 读取整个块的 K 和 V
        # K: [block_size, head_dim], 需要转置为 [head_dim, block_size]
        # V: [block_size, head_dim]
        cache_offs = (
            safe_physical_block_id * stride_cache_block
            + offs_n[:, None] * stride_cache_slot
            + kv_head_idx * stride_cache_head
            + offs_d[None, :]
        )

        k = tl.load(
            key_cache_ptr + cache_offs,
            mask=kv_valid[:, None] & (offs_d[None, :] < head_dim) & should_process,
            other=0.0,
        )  # [block_size, head_dim], 保持 fp16

        v = tl.load(
            value_cache_ptr + cache_offs,
            mask=kv_valid[:, None] & (offs_d[None, :] < head_dim) & should_process,
            other=0.0,
        )  # [block_size, head_dim], 保持 fp16

        # 转置 K: [block_size, head_dim] -> [head_dim, block_size]
        k = tl.trans(k)  # [head_dim, block_size]

        # 计算 QK^T: [BLOCK_M, head_dim] @ [head_dim, block_size] = [BLOCK_M, block_size]
        # 确保 q 和 k 类型一致后再做矩阵乘法
        # 使用 k 的数据类型（通常是 fp16）进行高效计算
        q_compute = q.to(k.dtype)
        qk = tl.dot(q_compute, k)  # fp16 矩阵乘法，高效
        qk = qk.to(tl.float32) * scale  # 转 fp32 后再 scale，用于 softmax
        qk = tl.where(mask, qk, float("-inf"))

        # Online softmax 更新（fp32）
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))  # [BLOCK_M]
        alpha = tl.exp(m_i - m_ij)  # [BLOCK_M]
        p = tl.exp(qk - m_ij[:, None])  # [BLOCK_M, block_size], fp32

        # 更新累积输出: acc = acc * alpha + p @ v
        acc = acc * alpha[:, None]  # [BLOCK_M, head_dim]
        # p 是 fp32，转回 v 的类型做矩阵乘法
        p_compute = p.to(v.dtype)
        pv = tl.dot(p_compute, v)  # 用原始精度计算
        acc = acc + pv.to(tl.float32)  # 转 fp32 后累加

        # 更新累积和
        l_i = l_i * alpha + tl.sum(p, axis=1)  # [BLOCK_M]

        # 更新 max
        m_i = m_ij

    # 最终归一化
    acc = acc / l_i[:, None]

    # 写入输出
    o_offs = (
        (seq_start + offs_m[:, None]) * stride_o_token + head_idx * stride_o_head + offs_d[None, :]
    )
    tl.store(
        output_ptr + o_offs,
        acc,
        mask=query_valid[:, None] & (offs_d[None, :] < head_dim),
    )


# ============================================================================
# Python 包装函数
# ============================================================================


def write_kv_to_cache_triton(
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
    Triton kernel 版本的 KV cache 写入.

    使用 cu_seqlens 和 context_lens 来确定每个 token 的写入位置。

    Args:
        key: 新计算的 key tensor, shape [num_tokens, num_kv_heads, head_dim]
        value: 新计算的 value tensor, shape [num_tokens, num_kv_heads, head_dim]
        key_cache: 物理 key cache, shape [num_blocks, block_size, num_kv_heads, head_dim]
        value_cache: 物理 value cache, shape [num_blocks, block_size, num_kv_heads, head_dim]
        block_tables: Block 映射表, shape [batch_size, max_num_blocks]
        context_lens: 每个序列的上下文长度（写入前）, shape [batch_size]
        cu_seqlens: 累积序列长度, shape [batch_size + 1]
        block_size: 每个 block 的 token 数

    Example:
        >>> # 2 个序列，第一个序列 3 个 token，第二个序列 2 个 token
        >>> cu_seqlens = torch.tensor([0, 3, 5], dtype=torch.int32)
        >>> context_lens = torch.tensor([10, 15], dtype=torch.int32)  # 之前已有 10 和 15 个 tokens
        >>> # token 0,1,2 属于序列 0，写入位置为 10,11,12
        >>> # token 3,4 属于序列 1，写入位置为 15,16
    """
    num_tokens, num_kv_heads, head_dim = key.shape
    batch_size = block_tables.shape[0]

    # Ensure cu_seqlens is int32
    if cu_seqlens.dtype != torch.int32:
        cu_seqlens = cu_seqlens.to(torch.int32)
    if context_lens.dtype != torch.int32:
        context_lens = context_lens.to(torch.int32)

    # Launch kernel
    grid = (num_tokens, num_kv_heads)

    _write_kv_kernel[grid](
        key,
        value,
        key_cache,
        value_cache,
        cu_seqlens,
        context_lens,
        block_tables,
        num_tokens=num_tokens,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        block_size=block_size,
        batch_size=batch_size,
        stride_key_token=key.stride(0),
        stride_key_head=key.stride(1),
        stride_value_token=value.stride(0),
        stride_value_head=value.stride(1),
        stride_cache_block=key_cache.stride(0),
        stride_cache_slot=key_cache.stride(1),
        stride_cache_head=key_cache.stride(2),
        stride_bt_batch=block_tables.stride(0),
        stride_bt_block=block_tables.stride(1),
    )


def paged_attention_decode_triton(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    block_size: int,
    scale: float,
    *,
    include_current: bool = True,
    num_seqs: int | None = None,
    batch_offset: int = 0,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Decode 阶段的 paged attention（每个序列只有 1 个 query token）。

    这是一个独立的 host 端函数，专门处理 decode 场景，直接调用 _paged_attention_decode_kernel。

    注意：context_lens 应该是写入新 KV 后的长度（包括当前 token）。

    Args:
        query: Query tensor, shape [batch_size, num_heads, head_dim]
        key_cache: 物理 key cache, shape [num_blocks, block_size, num_kv_heads, head_dim]
        value_cache: 物理 value cache, shape [num_blocks, block_size, num_kv_heads, head_dim]
        block_tables: Block 映射表, shape [batch_size, max_num_blocks]
        context_lens: 每个序列的上下文长度；默认包括当前 token，
            ``include_current=False`` 时表示写入前的长度
        block_size: 每个 block 的 token 数
        scale: Attention scale factor (通常是 1/sqrt(head_dim))
        include_current: ``context_lens`` 是否已包含当前 token；为 ``False`` 时
            kernel 内部加 1

    Returns:
        Attention output, shape [batch_size, num_heads, head_dim]
    """
    num_tokens, num_heads, head_dim = query.shape
    num_kv_heads = key_cache.shape[2]
    num_seqs = int(num_tokens) if num_seqs is None else int(num_seqs)
    batch_offset = int(batch_offset)

    # 确保所有形状参数都是 Python int（Triton constexpr 需要）
    num_heads = int(num_heads)
    num_kv_heads = int(num_kv_heads)
    head_dim = int(head_dim)

    # 分配输出（混合批复用整块 output，靠 batch_offset 定位）
    output = torch.empty_like(query) if out is None else out

    # 调用 decode kernel（每次处理整个 block）
    grid = (num_seqs, num_heads)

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
        include_current=include_current,
        batch_offset=batch_offset,
    )

    return output


def paged_attention_prefill_triton(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    cu_seqlens: torch.Tensor,
    block_size: int,
    scale: float,
    *,
    num_seqs: int | None = None,
    batch_offset: int = 0,
    max_query_len: int | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Prefill 阶段的 paged attention（每个序列有多个 query tokens）。

    这是一个独立的 host 端函数，专门处理 prefill 场景，直接调用 _paged_attention_prefill_kernel。

    注意：
    - context_lens 应该是写入新 KV 后的长度（包括当前所有新 tokens）
    - 支持 causal attention（prefill 场景必需）
    - kernel 内部按物理块读取，每次读取一个完整的块

    Args:
        query: Query tensor, shape [num_tokens, num_heads, head_dim]
        key_cache: 物理 key cache, shape [num_blocks, block_size, num_kv_heads, head_dim]
        value_cache: 物理 value cache, shape [num_blocks, block_size, num_kv_heads, head_dim]
        block_tables: Block 映射表, shape [batch_size, max_num_blocks]
        context_lens: 每个序列的上下文长度（写入前），shape [batch_size]
        cu_seqlens: 累积序列长度, shape [batch_size + 1]
        block_size: 每个 block 的 token 数
        scale: Attention scale factor (通常是 1/sqrt(head_dim))

    Returns:
        Attention output, shape [num_tokens, num_heads, head_dim]
    """
    num_tokens, num_heads, head_dim = query.shape
    num_kv_heads = key_cache.shape[2]
    batch_size = block_tables.shape[0] if num_seqs is None else int(num_seqs)
    batch_offset = int(batch_offset)

    # 确保所有形状参数都是 Python int（Triton constexpr 需要）
    num_heads = int(num_heads)
    num_kv_heads = int(num_kv_heads)
    head_dim = int(head_dim)
    batch_size = int(batch_size)

    # 确保 cu_seqlens 和 context_lens 是 int32 类型
    if cu_seqlens.dtype != torch.int32:
        cu_seqlens = cu_seqlens.to(torch.int32)
    if context_lens.dtype != torch.int32:
        context_lens = context_lens.to(torch.int32)

    # 计算最大序列长度（用于确定 grid 大小）。生产路径由 ModelRunner 传
    # max_query_len，避免每层每序列都做一次 `.item()` 同步。
    if max_query_len is None:
        max_seq_len = 0
        for i in range(batch_offset, batch_offset + batch_size):
            seq_len = int(cu_seqlens[i + 1].item() - cu_seqlens[i].item())
            max_seq_len = max(max_seq_len, seq_len)
    else:
        max_seq_len = int(max_query_len)

    # 选择 block 大小（降低以避免 shared memory 超限）
    # 硬件限制: 101376 bytes, 需要为 Q/K/V 和中间结果预留空间
    block_m = 32

    # 分配输出（混合批复用整块 output，靠 batch_offset 定位）
    output = torch.empty_like(query) if out is None else out

    # 调用 prefill kernel
    # Grid: (batch_size, num_heads, cdiv(max_seq_len, BLOCK_M))
    grid = (batch_size, num_heads, triton.cdiv(max_seq_len, block_m))

    _paged_attention_prefill_kernel[grid](
        query,
        key_cache,
        value_cache,
        output,
        block_tables,
        cu_seqlens,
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
        block_m=block_m,
        batch_offset=batch_offset,
    )

    return output


def paged_attention_triton(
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
    *,
    decode_query_count: int | None = None,
    max_prefill_query_len: int | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Triton kernel 实现的 Paged Attention.

    这是一个高性能的 zero-copy 实现，直接从分页的物理内存中读取 KV cache。
    支持 decode 和 prefill 两种模式。

    统一架构：
    1. 先统一用 Triton 写入 KV cache
    2. 再根据模式选择 attention 计算路径
       - Decode: 使用 Triton decode kernel
       - Prefill: 使用 Triton prefill kernel

    GQA 的 head 分组由 kernel 从张量形状自行推出（``num_heads // num_kv_heads``），
    因此这里不需要额外的 ``num_kv_groups`` 参数。

    Args:
        query: Query tensor, shape [num_tokens, num_heads, head_dim]
        key: 新计算的 Key tensor, shape [num_tokens, num_kv_heads, head_dim]
        value: 新计算的 Value tensor, shape [num_tokens, num_kv_heads, head_dim]
        key_cache: 物理 key cache, shape [num_blocks, block_size, num_kv_heads, head_dim]
        value_cache: 物理 value cache, shape [num_blocks, block_size, num_kv_heads, head_dim]
        block_tables: Block 映射表, shape [batch_size, max_num_blocks]
        context_lens: 每个序列的上下文长度（写入前）, shape [batch_size]
        cu_seqlens: 累积序列长度, shape [batch_size + 1]
        block_size: 每个 block 的 token 数
        scale: Attention scale factor (通常是 1/sqrt(head_dim))
        decode_query_count: 混合批中前多少个序列是 decode（scheduler 保证
            decode 在前）。为 None 时按 ``num_tokens == batch_size`` 推断。
        max_prefill_query_len: prefill 段中最长的 query 长度，用于决定 grid z；
            为 None 时由 prefill wrapper 逐序列读取。
        out: 可选输出缓冲区；混合批复用同一个张量，避免 concat。

    Returns:
        Attention output, shape [num_tokens, num_heads, head_dim]
    """
    num_tokens, num_heads, head_dim = query.shape
    batch_size = block_tables.shape[0]

    if decode_query_count is None:
        # 旧行为：整批都是 decode，或整批都是 prefill。
        decode_query_count = num_tokens if num_tokens == batch_size else 0
    decode_query_count = min(max(int(decode_query_count), 0), batch_size)
    prefill_query_count = batch_size - decode_query_count

    # ========================================================================
    # 第一步：统一写入 KV cache（整个 batch 只写一次）
    # ========================================================================
    write_kv_to_cache_triton(
        key, value, key_cache, value_cache, block_tables, context_lens, cu_seqlens, block_size
    )

    # ========================================================================
    # 第二步：decode / prefill 分别调用对应 kernel
    # ========================================================================
    output = torch.empty_like(query) if out is None else out

    if decode_query_count:
        # 这里传写入前的长度，kernel 内部补上刚写入的新 token。
        paged_attention_decode_triton(
            query,
            key_cache,
            value_cache,
            block_tables,
            context_lens,
            block_size,
            scale,
            include_current=False,
            num_seqs=decode_query_count,
            batch_offset=0,
            out=output,
        )
    if prefill_query_count:
        paged_attention_prefill_triton(
            query,
            key_cache,
            value_cache,
            block_tables,
            context_lens,
            cu_seqlens,
            block_size,
            scale,
            num_seqs=prefill_query_count,
            batch_offset=decode_query_count,
            max_query_len=max_prefill_query_len,
            out=output,
        )

    return output
