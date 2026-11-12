"""SwiGLU 激活的 Triton 实现（纯推理，仅前向）

与 ``minivllm.layers.mlp.SwiGLU_MLP`` 中的 ``act_fn(gate) * up`` 数值等价。

注意参数顺序：mini-vllm 的 MLP 用 ``act(gate_proj(x)) * up_proj(x)``，
因此第二个参数是 **up 分支**（不是通常 GLU 记法里的 "value"）。
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _swiglu_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """out = SiLU(gate) * up"""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # 升到 fp32 计算：sigmoid 在 fp16 下的相对误差会直接传到输出
    gate = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    out = (gate * tl.sigmoid(gate)) * up

    tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """
    SwiGLU 前向：``SiLU(gate) * up``

    Args:
        gate: [..., dim] 门控分支
        up: [..., dim] 上投影分支，形状需与 gate 一致

    Returns:
        与输入同形状、同 dtype 的输出
    """
    if gate.shape != up.shape:
        raise ValueError(f"gate 与 up 形状必须一致：{gate.shape} vs {up.shape}")

    gate = gate.contiguous()
    up = up.contiguous()
    out = torch.empty_like(gate)

    n_elements = gate.numel()
    if n_elements == 0:
        return out

    _swiglu_kernel[(triton.cdiv(n_elements, 1024),)](
        gate,
        up,
        out,
        n_elements,
        BLOCK_SIZE=1024,
    )

    return out
