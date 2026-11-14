"""RoPE（旋转位置编码）的 Triton 实现（纯推理，仅前向）

语义与 ``minivllm.layers.rotary_embedding.apply_rotary_pos_emb`` 一致，
即 **前后半段配对**（rotate_half）：

    y[..., :d/2] = x[..., :d/2] * cos - x[..., d/2:] * sin
    y[..., d/2:] = x[..., :d/2] * sin + x[..., d/2:] * cos

注意这不是「相邻元素配对」（x[::2] / x[1::2]）的写法，两者不可混用。

cos/sin 为预先算好的 ``[max_position, head_dim]`` fp32 表，只读取前 d/2 列
（后半段与前半段取值相同，只是 rotate_half 广播方式的产物）。
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _rope_apply(ptr, base, half_dim, cos, sin, offs, mask):
    """对 ptr 指向的一个 head 原地施加旋转"""
    x1 = tl.load(ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(ptr + base + half_dim + offs, mask=mask, other=0.0).to(tl.float32)

    out_dtype = ptr.dtype.element_ty
    tl.store(ptr + base + offs, (x1 * cos - x2 * sin).to(out_dtype), mask=mask)
    tl.store(ptr + base + half_dim + offs, (x1 * sin + x2 * cos).to(out_dtype), mask=mask)


@triton.jit
def _rope_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    stride_pos_batch,
    stride_q_batch,
    stride_q_head,
    stride_q_seq,
    stride_k_batch,
    stride_k_head,
    stride_k_seq,
    head_dim,
    half_dim,
    BLOCK_HALF: tl.constexpr,
):
    """
    每个 program 处理一个 (batch, head, seq) 位置，同时对 q 和 k 施加旋转。

    grid = (batch, head, seq)。seq 放在 z 维（上限 65535），对
    max_model_len <= 8192 的模型足够。

    旋转在 fp32 中计算：cos/sin 本身是 fp32 表，在 fp16 下做乘加会放大误差。
    """
    batch = tl.program_id(0)
    head = tl.program_id(1)
    seq = tl.program_id(2)

    position = tl.load(pos_ptr + batch * stride_pos_batch + seq)
    offs = tl.arange(0, BLOCK_HALF)
    mask = offs < half_dim

    cos = tl.load(cos_ptr + position * head_dim + offs, mask=mask, other=1.0).to(tl.float32)
    sin = tl.load(sin_ptr + position * head_dim + offs, mask=mask, other=0.0).to(tl.float32)

    _rope_apply(
        q_ptr,
        batch * stride_q_batch + head * stride_q_head + seq * stride_q_seq,
        half_dim,
        cos,
        sin,
        offs,
        mask,
    )
    _rope_apply(
        k_ptr,
        batch * stride_k_batch + head * stride_k_head + seq * stride_k_seq,
        half_dim,
        cos,
        sin,
        offs,
        mask,
    )


def _layout(t: torch.Tensor) -> tuple[int, int, int, int, int, int]:
    """
    把 q/k 归一化成 (num_batch, num_heads, num_seq, stride_b, stride_h, stride_s)。

    支持两种布局：
    - ``[num_tokens, num_heads, head_dim]``（PagedAttention 路径）
    - ``[batch, num_heads, seq, head_dim]``（传统 KV cache 路径）
    """
    if t.ndim == 3:
        num_tokens, num_heads, _ = t.shape
        return 1, num_heads, num_tokens, 0, t.stride(1), t.stride(0)

    batch, num_heads, seq, _ = t.shape
    return batch, num_heads, seq, t.stride(0), t.stride(1), t.stride(2)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    validate_range: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    对 q、k 施加 RoPE（**原地修改**）

    Args:
        q: ``[num_tokens, num_heads, head_dim]`` 或 ``[batch, num_heads, seq, head_dim]``。
           允许非连续（例如来自 qkv 切片的视图），stride 会传给 kernel
        k: 与 q 同布局、同形状
        cos_table: [max_position, head_dim] fp32
        sin_table: [max_position, head_dim] fp32
        position_ids: 与 q 前导维度对应，``[num_tokens]`` 或 ``[batch, seq]``
        validate_range: 是否用 ``position_ids.max()`` 校验越界。生产路径可由
            调用方保证位置范围，关闭后避免每层一次 GPU→CPU 同步。

    Returns:
        (q, k)：与输入是同一批张量（原地修改后返回，便于链式调用）

    Raises:
        ValueError: 形状或 dtype 不符合要求
    """
    if q.ndim not in (3, 4):
        raise ValueError(
            f"q/k 必须是 3 维 [tokens, heads, head_dim] 或 4 维 "
            f"[batch, heads, seq, head_dim]，实际 {q.shape}"
        )
    if q.ndim != k.ndim or q.shape[1:] != k.shape[1:]:
        raise ValueError(f"q/k 形状必须一致：{q.shape} vs {k.shape}")

    head_dim = q.shape[-1]
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim 必须是偶数，实际 {head_dim}")
    if cos_table.shape[1] != head_dim or sin_table.shape[1] != head_dim:
        raise ValueError(
            f"cos/sin 表宽度 ({cos_table.shape[1]}/{sin_table.shape[1]}) "
            f"与 head_dim ({head_dim}) 不匹配"
        )

    num_batch, num_heads, num_seq, _, _, _ = _layout(q)
    if num_seq == 0 or num_batch == 0:
        return q, k

    position_ids = position_ids.to(device=q.device, dtype=torch.int64).reshape(num_batch, num_seq)

    if validate_range:
        max_position = cos_table.shape[0]
        max_id = int(position_ids.max())
        if max_id >= max_position:
            raise ValueError(f"位置 {max_id} 超出 cos/sin 表范围 (max_position={max_position})")

    _, _, _, stride_q_b, stride_q_h, stride_q_s = _layout(q)
    _, _, _, stride_k_b, stride_k_h, stride_k_s = _layout(k)

    # cos/sin 表按 head_dim 宽度索引，必须连续
    cos_table = cos_table.contiguous()
    sin_table = sin_table.contiguous()

    _rope_kernel[(num_batch, num_heads, num_seq)](
        q,
        k,
        cos_table,
        sin_table,
        position_ids,
        position_ids.stride(0),
        stride_q_b,
        stride_q_h,
        stride_q_s,
        stride_k_b,
        stride_k_h,
        stride_k_s,
        head_dim,
        head_dim // 2,
        BLOCK_HALF=triton.next_power_of_2(head_dim // 2),
    )

    return q, k
