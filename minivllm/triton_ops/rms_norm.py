"""RMSNorm 的 Triton 实现（纯推理，仅前向）

与 torch 参考实现 ``minivllm.layers.rms_norm.RMSNorm`` 数值等价。
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _rms_norm_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    n_cols,
    eps,
    BLOCK_COLS: tl.constexpr,
):
    """
    每个 program 处理一行（一个 token）。

    归约在 fp32 中进行：fp16 下对 2048 维求平方和会明显丢精度，
    必须在 fp32 里累加后再转换。
    """
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_COLS)
    mask = cols < n_cols

    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)

    mean_square = tl.sum(x * x, axis=0) / n_cols
    rrms = 1.0 / tl.sqrt(mean_square + eps)

    # 越界位置 x 为 0，权重取任意值都不影响结果
    weight = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = x * rrms * weight

    tl.store(y_ptr + row * n_cols + cols, y.to(y_ptr.dtype.element_ty), mask=mask)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """
    RMSNorm 前向：``y = x / sqrt(mean(x^2) + eps) * weight``

    Args:
        x: [..., dim] 任意前导维度的输入
        weight: [dim] 缩放参数
        eps: 数值稳定项

    Returns:
        与 x 同形状、同 dtype 的输出
    """
    dim = weight.shape[0]
    if x.shape[-1] != dim:
        raise ValueError(f"最后一维 ({x.shape[-1]}) 与 weight ({dim}) 不匹配")

    x = x.contiguous()
    y = torch.empty_like(x)

    n_rows = x.numel() // dim
    if n_rows == 0:
        return y

    _rms_norm_kernel[(n_rows,)](
        x.view(n_rows, dim),
        weight,
        y.view(n_rows, dim),
        dim,
        eps,
        BLOCK_COLS=triton.next_power_of_2(dim),
    )

    return y
