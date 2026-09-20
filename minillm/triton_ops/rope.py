"""RoPE（旋转位置编码）的 Triton 实现（纯推理，仅前向）

语义与 ``minillm.layers.rotary_embedding.apply_rotary_pos_emb`` 一致，
即 **前后半段配对**（rotate_half）：

    y[..., :d/2]  = x[..., :d/2] * cos - x[..., d/2:] * sin
    y[..., d/2:]  = x[..., :d/2] * sin + x[..., d/2:] * cos

注意这不是「相邻元素配对」（x[::2] / x[1::2]）的写法，两者不可混用。

cos/sin 表为预先算好的 ``[max_position, head_dim]`` fp32 表，取前 d/2 列即可
（后半段与前半段取值相同，对应 rotate_half 的广播方式）。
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
    stride_q_token,
    stride_q_head,
    stride_k_token,
    stride_k_head,
    head_dim,
    half_dim,
    BLOCK_HALF: tl.constexpr,
):
    """
    每个 program 处理一个 (token, head)，同时对 q 和 k 施加旋转。

    旋转在 fp32 中计算：cos/sin 本身是 fp32 表，在 fp16 下做乘加会放大误差。
    """
    token = tl.program_id(0)
    head = tl.program_id(1)

    position = tl.load(pos_ptr + token)
    offs = tl.arange(0, BLOCK_HALF)
    mask = offs < half_dim

    cos = tl.load(cos_ptr + position * head_dim + offs, mask=mask, other=1.0).to(tl.float32)
    sin = tl.load(sin_ptr + position * head_dim + offs, mask=mask, other=0.0).to(tl.float32)

    _rope_apply(
        q_ptr, token * stride_q_token + head * stride_q_head, half_dim, cos, sin, offs, mask
    )
    _rope_apply(
        k_ptr, token * stride_k_token + head * stride_k_head, half_dim, cos, sin, offs, mask
    )


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    position_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    对 q、k 施加 RoPE（**原地修改**）

    Args:
        q: [num_tokens, num_heads, head_dim]，允许非连续（stride 会传给 kernel）
        k: 同 q
        cos_table: [max_position, head_dim] fp32
        sin_table: [max_position, head_dim] fp32
        position_ids: [num_tokens] 每个 token 的绝对位置

    Returns:
        (q, k)：与输入是同一批张量（原地修改后返回，便于链式调用）

    Raises:
        ValueError: 形状或 dtype 不符合要求
    """
    if q.ndim != 3 or k.ndim != 3:
        raise ValueError(f"q/k 必须是 3 维 [tokens, heads, head_dim]，实际 {q.shape} / {k.shape}")
    if q.shape[1:] != k.shape[1:]:
        raise ValueError(f"q/k 的 (num_heads, head_dim) 必须一致：{q.shape[1:]} vs {k.shape[1:]}")

    head_dim = q.shape[2]
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim 必须是偶数，实际 {head_dim}")
    if cos_table.shape[1] != head_dim or sin_table.shape[1] != head_dim:
        raise ValueError(
            f"cos/sin 表宽度 ({cos_table.shape[1]}/{sin_table.shape[1]}) "
            f"与 head_dim ({head_dim}) 不匹配"
        )

    num_tokens = q.shape[0]
    if num_tokens == 0:
        return q, k

    position_ids = position_ids.to(device=q.device, dtype=torch.int64)
    max_position = cos_table.shape[0]
    if num_tokens > 0:
        max_id = int(position_ids.max())
        if max_id >= max_position:
            raise ValueError(f"位置 {max_id} 超出 cos/sin 表范围 (max_position={max_position})")

    # cos/sin 表按 head_dim 宽度索引，必须连续
    cos_table = cos_table.contiguous()
    sin_table = sin_table.contiguous()

    _rope_kernel[(num_tokens, q.shape[1])](
        q,
        k,
        cos_table,
        sin_table,
        position_ids,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        head_dim,
        head_dim // 2,
        BLOCK_HALF=triton.next_power_of_2(head_dim // 2),
    )

    return q, k
