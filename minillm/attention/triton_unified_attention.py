# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unified Triton attention kernel supporting both prefill and decode.

Adapted from vLLM for miniLLM project.
Simplified version without FP8 quantization, tensor descriptors, and other advanced features.
"""

from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:
    TRITON_AVAILABLE = False
    triton = None
    tl = None

from minillm.attention.triton_attention_helpers import (
    apply_alibi_to_score,
    apply_softcap,
    cdiv_fn,
    compute_kv_seq_mask,
    compute_tile_loop_bounds,
    find_seq_idx,
    init_softmax_M,
    load_qq_bias_tile,
    resolve_seq_and_query_len,
    softmax_step,
    store_segm_reduce_scalars,
)

if TRITON_AVAILABLE:

    @triton.jit
    def kernel_unified_attention(
        # Output destination for the 2D path.  In 3D mode per-segment partials
        # go to the ``segm_*`` tensors (see bottom of signature) and
        # ``output_ptr`` is unused (callers may pass any non-null pointer).
        output_ptr,
        # Inputs
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        sink_ptr,
        block_tables_ptr,
        seq_lens_ptr,
        alibi_slopes_ptr,
        qq_bias_ptr,
        # Scalars
        scale,
        softcap,
        num_query_heads: tl.constexpr,  # int
        num_queries_per_kv: tl.constexpr,  # int
        block_table_stride: tl.int64,  # int
        query_stride_0: tl.int64,  # int
        query_stride_1: tl.int64,  # int, should be equal to head_size
        output_stride_0: tl.int64,  # int
        output_stride_1: tl.int64,  # int, should be equal to head_size
        qq_bias_stride_0: tl.int64,  # int
        BLOCK_SIZE: tl.constexpr,  # int
        TILE_SIZE: tl.constexpr,  # int must be power of 2
        HEAD_SIZE: tl.constexpr,  # int
        HEAD_SIZE_PADDED: tl.constexpr,  # int, must be power of 2
        USE_ALIBI_SLOPES: tl.constexpr,  # bool
        USE_ALIBI_SQRT: tl.constexpr,  # bool
        USE_QQ_BIAS: tl.constexpr,  # bool
        USE_SOFTCAP: tl.constexpr,  # bool
        USE_SINKS: tl.constexpr,  # bool
        SLIDING_WINDOW: tl.constexpr,  # int
        USE_CAUSAL: tl.constexpr,  # bool
        USE_PER_SEQ_CAUSAL: tl.constexpr,  # bool
        per_seq_causal_ptr,  # [num_seqs] bool, or None
        USE_MM_PREFIX: tl.constexpr,  # bool
        MAX_MM_RANGES: tl.constexpr,  # int
        mm_prefix_range_ptr,
        stride_k_cache_0: tl.int64,  # int
        stride_k_cache_1: tl.int64,  # int
        stride_k_cache_2: tl.int64,  # int
        stride_k_cache_3: tl.constexpr,  # int
        stride_v_cache_0: tl.int64,  # int
        stride_v_cache_1: tl.int64,  # int
        stride_v_cache_2: tl.int64,  # int
        stride_v_cache_3: tl.constexpr,  # int
        query_start_len_ptr,
        BLOCK_Q: tl.constexpr,
        num_seqs: tl.int32,
        BLOCK_M: tl.constexpr,
        NUM_SEGMENTS_PER_SEQ: tl.constexpr,
        # Toggles 2D vs 3D layout.  The 2D path runs the full sequence in one
        # tile loop and writes to ``output_ptr``.  The 3D path scopes the loop
        # to ``[segm_idx, segm_idx+1) × tiles_per_segment`` and writes
        # per-segment partials, finalized by ``reduce_segments``.
        IS_3D: tl.constexpr,
        # Per-segment outputs: used in 3D mode; unused in 2D (IS_3D=False).
        segm_output_ptr=None,
        segm_max_ptr=None,
        segm_expsum_ptr=None,
        CHUNK_LOOKBACK: tl.constexpr = -1,
        CHUNK_SIZE: tl.constexpr = -1,
    ):
        q_block_global_idx = tl.program_id(0)
        kv_head_idx = tl.program_id(1)
        segm_idx = tl.program_id(2) if IS_3D else 0

        (
            seq_idx,
            q_block_local_idx,
            cur_batch_in_all_start_index,
            cur_batch_query_len,
            seq_len,
        ) = resolve_seq_and_query_len(
            query_start_len_ptr, seq_lens_ptr, q_block_global_idx, num_seqs, BLOCK_Q
        )

        if q_block_local_idx * BLOCK_Q >= cur_batch_query_len:
            return

        if IS_3D:
            tiles_per_segment = cdiv_fn(seq_len, NUM_SEGMENTS_PER_SEQ * TILE_SIZE)
            if segm_idx * tiles_per_segment * TILE_SIZE >= seq_len:
                return
        else:
            tiles_per_segment = 0

        offs_m = tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_SIZE_PADDED)
        offs_t = tl.arange(0, TILE_SIZE)
        query_pos = q_block_local_idx * BLOCK_Q + offs_m // num_queries_per_kv

        query_offset_0 = cur_batch_in_all_start_index + query_pos
        query_offset_1 = kv_head_idx * num_queries_per_kv + offs_m % num_queries_per_kv
        query_offset = (
            query_offset_0[:, None] * query_stride_0
            + query_offset_1[:, None] * query_stride_1
            + offs_d[None, :]
        )

        dim_mask = tl.where(offs_d < HEAD_SIZE, 1, 0).to(tl.int1)
        query_mask_0 = tl.where(query_pos < cur_batch_query_len, 1, 0).to(tl.int1)
        query_mask_1 = tl.where(query_offset_1 < num_query_heads, 1, 0).to(tl.int1)

        # Q : (BLOCK_M, HEAD_SIZE_PADDED)
        Q = tl.load(
            query_ptr + query_offset,
            mask=dim_mask[None, :] & query_mask_0[:, None] & query_mask_1[:, None],
            other=0.0,
        )

        block_table_offset = seq_idx * block_table_stride

        M = init_softmax_M(
            sink_ptr, query_offset_1, query_mask_1, segm_idx, BLOCK_M, USE_SINKS, IS_3D
        )
        L = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
        # acc : (BLOCK_M, HEAD_SIZE_PADDED)
        acc = tl.zeros([BLOCK_M, HEAD_SIZE_PADDED], dtype=tl.float32)
        score_scale = scale

        context_len = seq_len - cur_batch_query_len

        if USE_ALIBI_SLOPES:
            alibi_slope = tl.load(alibi_slopes_ptr + query_offset_1, mask=query_mask_1, other=0.0)

        if USE_QQ_BIAS:
            qq_bias_row_ptrs = qq_bias_ptr + query_pos[:, None] * qq_bias_stride_0

        loop_lo, loop_hi, max_seq_prefix_len = compute_tile_loop_bounds(
            context_len,
            seq_len,
            cur_batch_query_len,
            q_block_local_idx,
            segm_idx,
            tiles_per_segment,
            TILE_SIZE,
            BLOCK_M,
            BLOCK_Q,
            num_queries_per_kv,
            SLIDING_WINDOW,
            USE_MM_PREFIX,
            IS_3D,
            USE_CAUSAL,
            USE_PER_SEQ_CAUSAL,
            CHUNK_LOOKBACK,
            CHUNK_SIZE,
        )

        # iterate through tiles
        for j in range(loop_lo, loop_hi):
            seq_offset = j * TILE_SIZE + offs_t
            tile_mask = seq_offset < max_seq_prefix_len

            physical_block_idx = tl.load(
                block_tables_ptr + block_table_offset + seq_offset // BLOCK_SIZE
            ).to(tl.int64)

            v_offset = (
                physical_block_idx[:, None] * stride_v_cache_0
                + kv_head_idx * stride_v_cache_2
                + offs_d[None, :] * stride_v_cache_3
                + (seq_offset % BLOCK_SIZE)[:, None] * stride_v_cache_1
            )
            k_offset = (
                physical_block_idx[None, :] * stride_k_cache_0
                + kv_head_idx * stride_k_cache_2
                + offs_d[:, None] * stride_k_cache_3
                + (seq_offset % BLOCK_SIZE)[None, :] * stride_k_cache_1
            )
            # K : (HEAD_SIZE, TILE_SIZE)
            K = tl.load(
                key_cache_ptr + k_offset,
                mask=dim_mask[:, None] & tile_mask[None, :],
                other=0.0,
            )
            # V : (TILE_SIZE, HEAD_SIZE)
            V = tl.load(
                value_cache_ptr + v_offset,
                mask=dim_mask[None, :] & tile_mask[:, None],
                other=0.0,
            )

            query_abs_pos = context_len + query_pos[:, None]
            seq_mask = compute_kv_seq_mask(
                query_abs_pos,
                seq_offset,
                seq_idx,
                seq_len,
                mm_prefix_range_ptr,
                SLIDING_WINDOW,
                USE_MM_PREFIX,
                MAX_MM_RANGES,
                USE_CAUSAL,
                USE_PER_SEQ_CAUSAL,
                per_seq_causal_ptr,
                None,  # rswa_prefix_lens_ptr
                0,  # R_SWA_WINDOW
                False,  # USE_R_SWA
                CHUNK_LOOKBACK,
                CHUNK_SIZE,
                False,  # MM_PREFIX_CLAMP_SW
            )

            # S : (BLOCK_M, TILE_SIZE)
            S = tl.zeros(shape=(BLOCK_M, TILE_SIZE), dtype=tl.float32)
            S += score_scale * tl.dot(Q, K)

            if USE_SOFTCAP:
                S = apply_softcap(S, softcap)

            S = tl.where(query_mask_1[:, None] & query_mask_0[:, None] & seq_mask, S, float("-inf"))

            if USE_ALIBI_SLOPES:
                S = apply_alibi_to_score(
                    S, alibi_slope, seq_offset, context_len, query_pos, USE_ALIBI_SQRT
                )

            if USE_QQ_BIAS:
                S += load_qq_bias_tile(qq_bias_row_ptrs, seq_offset, context_len, qq_bias_stride_0)

            M, L, P, alpha = softmax_step(S, M, L)
            acc = acc * alpha[:, None]

            if SLIDING_WINDOW:
                qpos_lo = q_block_local_idx * BLOCK_Q
                dist = context_len + qpos_lo - seq_offset[:, None]
                if USE_PER_SEQ_CAUSAL:
                    is_causal_seq = tl.load(per_seq_causal_ptr + seq_idx)
                    sw_mask_v = tl.where(
                        is_causal_seq,
                        dist < SLIDING_WINDOW,
                        (dist < SLIDING_WINDOW) & (dist > -SLIDING_WINDOW),
                    )
                elif USE_CAUSAL:
                    sw_mask_v = dist < SLIDING_WINDOW
                else:
                    sw_mask_v = (dist < SLIDING_WINDOW) & (dist > -SLIDING_WINDOW)
                V = tl.where(sw_mask_v, V, 0.0)

            acc += tl.dot(P.to(V.dtype), V)

        # ---- Epilogue ---------------------------------------------------------
        if IS_3D:
            # Store per-segment partials; finalized by ``reduce_segments``.
            segm_output_offset = (
                query_offset_0[:, None].to(tl.int64)
                * (num_query_heads * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED)
                + query_offset_1[:, None] * (NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED)
                + segm_idx * HEAD_SIZE_PADDED
                + tl.arange(0, HEAD_SIZE_PADDED)[None, :]
            )
            tl.store(
                segm_output_ptr + segm_output_offset,
                acc,
                mask=dim_mask[None, :] & query_mask_0[:, None] & query_mask_1[:, None],
            )
            store_segm_reduce_scalars(
                segm_max_ptr,
                segm_expsum_ptr,
                query_offset_0,
                query_offset_1,
                segm_idx,
                M,
                L,
                query_mask_0,
                query_mask_1,
                num_query_heads,
                NUM_SEGMENTS_PER_SEQ,
            )
        else:
            acc = acc / L[:, None]
            output_offset = (
                query_offset_0[:, None] * output_stride_0
                + query_offset_1[:, None] * output_stride_1
                + offs_d[None, :]
            )
            tl.store(
                output_ptr + output_offset,
                acc,
                mask=dim_mask[None, :] & query_mask_0[:, None] & query_mask_1[:, None],
            )

    @triton.jit
    def reduce_segments(
        output_ptr,  # [num_tokens, num_query_heads, head_size]
        segm_output_ptr,
        # [num_tokens, num_query_heads, max_num_segments, head_size]
        segm_max_ptr,  # [num_tokens, num_query_heads, max_num_segments]
        segm_expsum_ptr,  # [num_tokens, num_query_heads, max_num_segments]
        seq_lens_ptr,  # [num_seqs]
        num_seqs,  # int
        num_query_heads: tl.constexpr,  # int
        output_stride_0: tl.int64,  # int
        output_stride_1: tl.int64,  # int, should be equal to head_size
        block_table_stride: tl.int64,  # int
        TILE_SIZE: tl.constexpr,  # int
        HEAD_SIZE: tl.constexpr,  # int, must be power of 2
        HEAD_SIZE_PADDED: tl.constexpr,  # int, must be power of 2
        query_start_len_ptr,  # [num_seqs+1]
        BLOCK_Q: tl.constexpr,  # int
        NUM_SEGMENTS_PER_SEQ: tl.constexpr,  # int
    ):
        query_token_idx = tl.program_id(0)
        query_head_idx = tl.program_id(1)

        seq_idx = find_seq_idx(query_start_len_ptr, query_token_idx, num_seqs, BLOCK_Q, False)

        # sequence len for this particular sequence
        seq_len = tl.load(seq_lens_ptr + seq_idx)

        # number of segments for this particular sequence
        num_segments = NUM_SEGMENTS_PER_SEQ
        tiles_per_segment = cdiv_fn(seq_len, num_segments * TILE_SIZE)

        # create masks for subsequent loads
        act_num_segments = cdiv_fn(seq_len, tiles_per_segment * TILE_SIZE)
        segm_mask = tl.arange(0, NUM_SEGMENTS_PER_SEQ) < tl.full(
            [NUM_SEGMENTS_PER_SEQ], act_num_segments, dtype=tl.int32
        )
        dim_mask = tl.where(tl.arange(0, HEAD_SIZE_PADDED) < HEAD_SIZE, 1, 0).to(tl.int1)

        # load segment maxima
        segm_offset = (
            query_token_idx.to(tl.int64) * (num_query_heads * NUM_SEGMENTS_PER_SEQ)
            + query_head_idx * NUM_SEGMENTS_PER_SEQ
            + tl.arange(0, NUM_SEGMENTS_PER_SEQ)
        )
        segm_max = tl.load(segm_max_ptr + segm_offset, mask=segm_mask, other=float("-inf"))
        overall_max = tl.max(segm_max)

        # load and rescale segment exp sums
        segm_expsum = tl.load(segm_expsum_ptr + segm_offset, mask=segm_mask, other=0.0)
        segm_expsum = segm_expsum * tl.exp(segm_max - overall_max)
        overall_expsum = tl.sum(segm_expsum)

        # load, rescale, and add segment attention outputs
        segm_output_offset = (
            query_token_idx.to(tl.int64)
            * (num_query_heads * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED)
            + query_head_idx * (NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED)
            + tl.arange(0, NUM_SEGMENTS_PER_SEQ)[:, None] * HEAD_SIZE_PADDED
            + tl.arange(0, HEAD_SIZE_PADDED)[None, :]
        )
        segm_output = tl.load(
            segm_output_ptr + segm_output_offset,
            mask=segm_mask[:, None] & dim_mask[None, :],
            other=0.0,
        )
        segm_output *= tl.exp(segm_max - overall_max)[:, None]
        acc_sum = tl.sum(segm_output, axis=0)
        # safely divide by overall_expsum, returning 0.0 if overall_expsum is 0
        acc = tl.where(overall_expsum == 0.0, 0.0, acc_sum / overall_expsum)

        # write result
        output_offset = (
            query_token_idx * output_stride_0
            + query_head_idx * output_stride_1
            + tl.arange(0, HEAD_SIZE_PADDED)
        )
        tl.store(output_ptr + output_offset, acc, mask=dim_mask)


def _get_tile_size(head_size: int, sliding_window: int, is_prefill: bool) -> int:
    """Select tile size for attention kernel."""
    if is_prefill:
        return 32
    # Decode uses smaller tiles
    return 16


def next_power_of_2(n: int) -> int:
    """Return the next power of 2 greater than or equal to n."""
    if n <= 0:
        return 1
    return 1 << (n - 1).bit_length()


def unified_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    out: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int,
    seqused_k: torch.Tensor,
    max_seqlen_k: int,
    softmax_scale: float,
    causal: bool,
    window_size: tuple[int, int],
    block_table: torch.Tensor,
    softcap: float = 0.0,
    seq_threshold_3d: int | None = None,
    num_par_softmax_segments: int | None = None,
    softmax_segm_output: torch.Tensor | None = None,
    softmax_segm_max: torch.Tensor | None = None,
    softmax_segm_expsum: torch.Tensor | None = None,
    alibi_slopes: torch.Tensor | None = None,
    qq_bias: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    mm_prefix_range: torch.Tensor | None = None,
):
    """Unified attention for both prefill and decode.

    Args:
        q: Query tensor [num_tokens, num_heads, head_size]
        k_cache: Key cache [num_blocks, block_size, num_kv_heads, head_size]
        v_cache: Value cache [num_blocks, block_size, num_kv_heads, head_size]
        out: Output tensor [num_tokens, num_heads, head_size]
        cu_seqlens_q: Cumulative sequence lengths [num_seqs + 1]
        max_seqlen_q: Maximum query sequence length
        seqused_k: Sequence lengths for KV cache [num_seqs]
        max_seqlen_k: Maximum KV sequence length
        softmax_scale: Softmax scale factor
        causal: Whether to use causal masking
        window_size: Sliding window size (left, right)
        block_table: Block table [num_seqs, max_num_blocks]
        softcap: Softcap value (0 = disabled)
        seq_threshold_3d: Threshold for using 3D kernel
        num_par_softmax_segments: Number of parallel softmax segments
        softmax_segm_output: Segment output buffer for 3D kernel
        softmax_segm_max: Segment max buffer for 3D kernel
        softmax_segm_expsum: Segment expsum buffer for 3D kernel
        alibi_slopes: ALiBi slopes [num_heads]
        qq_bias: QQ bias tensor
        sinks: Sink tokens [num_heads]
        mm_prefix_range: Multimodal prefix range
    """
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available")

    # Resolve causal: bool or per-seq tensor
    use_per_seq_causal = isinstance(causal, torch.Tensor)
    use_causal = bool(causal) if not use_per_seq_causal else True
    per_seq_causal_ptr = causal if use_per_seq_causal else None

    if sinks is not None:
        assert sinks.shape[0] == q.shape[1], "Sinks must be num_query_heads size"

    use_mm_prefix = False
    max_mm_ranges = 0
    if mm_prefix_range is not None:
        if mm_prefix_range.ndim == 3:
            use_mm_prefix = True
            max_mm_ranges = mm_prefix_range.shape[1]
        else:
            raise ValueError(f"Unsupported mm_prefix_range shape: {mm_prefix_range.shape}")

    use_alibi_slopes = alibi_slopes is not None
    use_qq_bias = qq_bias is not None

    block_size = k_cache.shape[1]
    num_seqs = len(seqused_k)
    num_query_heads = q.shape[1]
    num_kv_heads = k_cache.shape[2]
    num_queries_per_kv = num_query_heads // num_kv_heads
    head_size = q.shape[2]

    BLOCK_M = 16 if num_queries_per_kv <= 16 else next_power_of_2(num_queries_per_kv)
    BLOCK_Q = BLOCK_M // num_queries_per_kv

    total_num_q_blocks = q.shape[0] // BLOCK_Q + num_seqs

    sliding_window_val = 1 + window_size[0] if window_size[0] >= 0 else 0

    TILE_SIZE_PREFILL = _get_tile_size(head_size, sliding_window_val, is_prefill=True)
    TILE_SIZE_DECODE = _get_tile_size(head_size, sliding_window_val, is_prefill=False)

    head_size_padded = next_power_of_2(head_size)

    # Launch the 2D kernel if no 3D buffers or prefill or large batch
    use_3d = not (
        seq_threshold_3d is None
        or num_par_softmax_segments is None
        or softmax_segm_output is None
        or softmax_segm_max is None
        or softmax_segm_expsum is None
        or max_seqlen_q > 1
        or num_seqs > seq_threshold_3d
    )

    # 3D needs real segm tensors; 2D never touches them.
    segm_output_ptr = softmax_segm_output if use_3d else None
    segm_max_ptr = softmax_segm_max if use_3d else None
    segm_expsum_ptr = softmax_segm_expsum if use_3d else None
    num_segments = num_par_softmax_segments if use_3d else 1

    grid: tuple[Any, ...]
    if not use_3d:
        grid = (total_num_q_blocks, num_kv_heads)
        tile_size = TILE_SIZE_PREFILL
    else:
        grid = (total_num_q_blocks, num_kv_heads, num_par_softmax_segments)
        tile_size = TILE_SIZE_DECODE

    kernel_unified_attention[grid](
        output_ptr=out,
        segm_output_ptr=segm_output_ptr,
        segm_max_ptr=segm_max_ptr,
        segm_expsum_ptr=segm_expsum_ptr,
        query_ptr=q,
        key_cache_ptr=k_cache,
        value_cache_ptr=v_cache,
        sink_ptr=sinks if sinks is not None else q,
        block_tables_ptr=block_table,
        seq_lens_ptr=seqused_k,
        alibi_slopes_ptr=alibi_slopes if alibi_slopes is not None else q,
        qq_bias_ptr=qq_bias if qq_bias is not None else q,
        scale=softmax_scale,
        softcap=softcap,
        num_query_heads=num_query_heads,
        num_queries_per_kv=num_queries_per_kv,
        block_table_stride=block_table.stride(0),
        query_stride_0=q.stride(0),
        query_stride_1=q.stride(1),
        output_stride_0=out.stride(0),
        output_stride_1=out.stride(1),
        qq_bias_stride_0=qq_bias.stride(0) if use_qq_bias else 0,
        BLOCK_SIZE=block_size,
        TILE_SIZE=tile_size,
        HEAD_SIZE=head_size,
        HEAD_SIZE_PADDED=head_size_padded,
        USE_ALIBI_SLOPES=use_alibi_slopes,
        USE_ALIBI_SQRT=False,
        USE_QQ_BIAS=use_qq_bias,
        USE_SOFTCAP=(softcap > 0),
        USE_SINKS=(sinks is not None),
        SLIDING_WINDOW=(1 + window_size[0]),
        USE_CAUSAL=use_causal,
        USE_PER_SEQ_CAUSAL=use_per_seq_causal,
        per_seq_causal_ptr=per_seq_causal_ptr,
        USE_MM_PREFIX=use_mm_prefix,
        MAX_MM_RANGES=max_mm_ranges,
        mm_prefix_range_ptr=mm_prefix_range,
        stride_k_cache_0=k_cache.stride(0),
        stride_k_cache_1=k_cache.stride(1),
        stride_k_cache_2=k_cache.stride(2),
        stride_k_cache_3=k_cache.stride(3),
        stride_v_cache_0=v_cache.stride(0),
        stride_v_cache_1=v_cache.stride(1),
        stride_v_cache_2=v_cache.stride(2),
        stride_v_cache_3=v_cache.stride(3),
        query_start_len_ptr=cu_seqlens_q,
        BLOCK_Q=BLOCK_Q,
        num_seqs=num_seqs,
        BLOCK_M=BLOCK_M,
        NUM_SEGMENTS_PER_SEQ=num_segments,
        IS_3D=use_3d,
        num_warps=4,
        num_stages=1,
    )

    if use_3d:
        reduce_segments[(q.shape[0], num_query_heads)](
            output_ptr=out,
            segm_output_ptr=softmax_segm_output,
            segm_max_ptr=softmax_segm_max,
            segm_expsum_ptr=softmax_segm_expsum,
            seq_lens_ptr=seqused_k,
            num_seqs=num_seqs,
            num_query_heads=num_query_heads,
            output_stride_0=out.stride(0),
            output_stride_1=out.stride(1),
            block_table_stride=block_table.stride(0),
            TILE_SIZE=TILE_SIZE_DECODE,
            HEAD_SIZE=head_size,
            HEAD_SIZE_PADDED=head_size_padded,
            query_start_len_ptr=cu_seqlens_q,
            BLOCK_Q=BLOCK_Q,
            NUM_SEGMENTS_PER_SEQ=num_par_softmax_segments,
        )
