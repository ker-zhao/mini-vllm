"""triton_ops.swiglu 的正确性测试

对照两个参考实现：
1. 纯 torch 公式（独立 ground truth）
2. minivllm.layers.SwiGLU_MLP（模型实际使用的实现，验证参数顺序一致）
"""

import pytest
import torch
import torch.nn.functional as F

from minivllm.layers.mlp import SwiGLU_MLP
from minivllm.triton_ops import swiglu

from ._helpers import assert_close

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")

DTYPES = [torch.float32, torch.float16]


def torch_reference(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """纯 torch 公式：SiLU(gate) * up，与项目实现无关"""
    return F.silu(gate.float()).to(gate.dtype) * up


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(1024,), (4, 1024), (2, 8, 5504), (1, 2048, 5504)])
def test_matches_torch_reference(dtype, shape):
    """多维度形状下与纯 torch 公式一致"""
    torch.manual_seed(0)
    gate = torch.randn(*shape, device="cuda", dtype=dtype) * 3
    up = torch.randn(*shape, device="cuda", dtype=dtype)

    result = swiglu(gate, up)

    assert result.shape == gate.shape
    assert result.dtype == gate.dtype
    assert_close(result, torch_reference(gate, up), f"shape={shape} dtype={dtype}")


@pytest.mark.parametrize("dtype", DTYPES)
def test_argument_order_matches_mlp(dtype):
    """
    参数顺序必须是 (gate, up)，与 SwiGLU_MLP 的 act(gate_proj(x)) * up_proj(x) 一致。

    用固定权重的手工 MLP 对比，确保没有把两个分支搞反。
    """
    torch.manual_seed(0)
    hidden, intermediate = 64, 128
    x = torch.randn(2, 8, hidden, device="cuda", dtype=dtype)

    mlp = SwiGLU_MLP(hidden, intermediate, hidden_act="silu", bias=False).cuda().to(dtype)

    # 手工按 SwiGLU_MLP 的公式算一遍，其中激活换成 triton 实现
    gate = mlp.gate_proj(x)
    up = mlp.up_proj(x)
    expected = mlp.down_proj(swiglu(gate, up))
    actual = mlp(x)

    assert_close(actual, expected, "SwiGLU_MLP 与手工计算不一致")


def test_matches_gate_and_up_asymmetric():
    """gate 与 up 数值差异很大时也不能搞反顺序"""
    torch.manual_seed(0)
    gate = torch.randn(4, 512, device="cuda", dtype=torch.float16)
    up = torch.randn(4, 512, device="cuda", dtype=torch.float16) * 100

    result = swiglu(gate, up)
    swapped = swiglu(up, gate)

    assert_close(result, torch_reference(gate, up), "gate/up 顺序错误")
    assert not torch.allclose(result, swapped, rtol=1e-2, atol=1e-2)


def test_silu_accuracy_for_large_magnitude():
    """
    大输入下 sigmoid 需要足够精度。

    gate 幅值大时 SiLU 趋近 gate 本身或 0，fp16 直接算 sigmoid 的相对误差
    会被放大；这里验证相对误差仍在可控范围。
    """
    torch.manual_seed(0)
    gate = torch.randn(4, 512, device="cuda", dtype=torch.float16) * 20
    up = torch.ones(4, 512, device="cuda", dtype=torch.float16)

    result = swiglu(gate, up).float()
    expected = torch_reference(gate, up).float()

    rel = (result - expected).abs() / expected.abs().clamp(min=1e-3)
    assert rel.max().item() < 5e-3, f"相对误差过大: {rel.max().item():.3e}"


def test_non_contiguous_input():
    """非连续输入应自动处理"""
    torch.manual_seed(0)
    gate = torch.randn(4, 8, 256, device="cuda", dtype=torch.float32).transpose(0, 1)
    up = torch.randn(4, 8, 256, device="cuda", dtype=torch.float32).transpose(0, 1)
    assert not gate.is_contiguous() and not up.is_contiguous()
    assert gate.shape == up.shape

    assert_close(swiglu(gate, up), torch_reference(gate, up), "非连续输入")


def test_shape_mismatch_raises():
    """两个分支形状不一致时报错"""
    gate = torch.randn(4, 128, device="cuda")
    up = torch.randn(4, 256, device="cuda")

    with pytest.raises(ValueError, match="一致"):
        swiglu(gate, up)


def test_empty_input():
    """空输入返回空张量"""
    gate = torch.empty(0, 128, device="cuda")
    up = torch.empty(0, 128, device="cuda")

    result = swiglu(gate, up)

    assert result.shape == (0, 128)
