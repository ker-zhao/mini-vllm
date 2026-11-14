"""triton_ops.rms_norm 的正确性测试

对照两个参考实现：
1. 纯 torch 公式（不依赖项目代码，作为独立 ground truth）
2. minivllm.layers.RMSNorm（模型实际使用的实现）
"""

import pytest
import torch

from minivllm.layers.rms_norm import RMSNorm
from minivllm.triton_ops import fused_add_rms_norm, rms_norm

from ._helpers import assert_close

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")

DTYPES = [torch.float32, torch.float16]
EPS = 1e-6


def torch_reference(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """纯 torch 公式，独立于项目实现"""
    x_f = x.float()
    rrms = torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + eps)
    return (x_f * rrms).to(x.dtype) * weight


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(2048,), (8, 2048), (4, 8, 2048), (2, 3, 4, 128)])
def test_matches_torch_reference(dtype, shape):
    """多维度形状下与纯 torch 公式一致"""
    torch.manual_seed(0)
    dim = shape[-1]
    x = torch.randn(*shape, device="cuda", dtype=dtype)
    weight = torch.randn(dim, device="cuda", dtype=dtype)

    result = rms_norm(x, weight, EPS)

    assert result.shape == x.shape
    assert result.dtype == x.dtype
    assert_close(result, torch_reference(x, weight, EPS), f"shape={shape} dtype={dtype}")


@pytest.mark.parametrize("dtype", DTYPES)
def test_matches_layers_rmsnorm(dtype):
    """与模型实际使用的 layers.RMSNorm 一致"""
    torch.manual_seed(0)
    x = torch.randn(16, 2048, device="cuda", dtype=dtype)
    weight = torch.randn(2048, device="cuda", dtype=dtype)

    module = RMSNorm(2048, eps=EPS).cuda().to(dtype)
    module.weight.data.copy_(weight)

    assert_close(rms_norm(x, weight, EPS), module(x), "对比 layers.RMSNorm")


def test_fp32_reduction_precision():
    """
    归约必须在 fp32 中进行。

    fp16 下直接累加 2048 个平方项会明显丢精度，这里用一组
    幅值差异很大的输入来暴露这一点。
    """
    torch.manual_seed(0)
    x = torch.randn(4, 512, device="cuda", dtype=torch.float16) * 10
    x[:, 0] = 1e3  # 制造一个远大于其余元素的离群值
    weight = torch.ones(512, device="cuda", dtype=torch.float16)

    result = rms_norm(x, weight, EPS)
    expected = torch_reference(x, weight, EPS)

    assert_close(result, expected, "fp32 归约精度")
    # 逐元素相对误差应远小于 fp16 的 1e-3
    rel = (result.float() - expected.float()).abs() / expected.float().abs().clamp(min=1e-3)
    assert rel.max().item() < 1e-2, f"相对误差过大: {rel.max().item():.3e}"


def test_unit_weight_matches_torch_rsqrt():
    """weight=1 时退化为纯归一化"""
    torch.manual_seed(0)
    x = torch.randn(8, 128, device="cuda", dtype=torch.float16)
    weight = torch.ones(128, device="cuda", dtype=torch.float16)

    result = rms_norm(x, weight, EPS)
    expected = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + EPS)).to(
        torch.float16
    )

    assert_close(result, expected, "unit weight")


def test_non_contiguous_input():
    """非连续输入应自动处理（内部 contiguous 后再送入 kernel）"""
    torch.manual_seed(0)
    base = torch.randn(8, 4, 128, device="cuda", dtype=torch.float32)
    x = base.transpose(0, 1)  # [4, 8, 128]，非连续
    assert not x.is_contiguous()

    weight = torch.randn(128, device="cuda", dtype=torch.float32)

    assert_close(rms_norm(x, weight, EPS), torch_reference(x, weight, EPS), "非连续输入")


def test_dimension_mismatch_raises():
    """最后一维与 weight 不一致时报错"""
    x = torch.randn(4, 128, device="cuda")
    weight = torch.randn(256, device="cuda")

    with pytest.raises(ValueError, match="不匹配"):
        rms_norm(x, weight, EPS)


def test_empty_input():
    """空输入返回空张量，不应崩在 kernel 启动上"""
    x = torch.empty(0, 128, device="cuda")
    weight = torch.randn(128, device="cuda")

    result = rms_norm(x, weight, EPS)

    assert result.shape == (0, 128)


@pytest.mark.parametrize("dtype", DTYPES)
def test_fused_add_rms_norm_matches_separate(dtype):
    """融合 add+RMSNorm 与“先 add 再 RMSNorm”数值一致，且原地更新 residual."""
    torch.manual_seed(0)
    x = torch.randn(16, 2048, device="cuda", dtype=dtype)
    residual = torch.randn(16, 2048, device="cuda", dtype=dtype)
    weight = torch.randn(2048, device="cuda", dtype=dtype)

    expected_sum = x + residual
    expected = torch_reference(expected_sum, weight, EPS)

    result, updated = fused_add_rms_norm(x.clone(), residual.clone(), weight, EPS)

    assert_close(updated, expected_sum, "residual 更新")
    assert_close(result, expected, f"融合 RMSNorm dtype={dtype}")


def test_fused_add_rms_norm_shape_mismatch_raises():
    x = torch.randn(4, 128, device="cuda")
    residual = torch.randn(4, 256, device="cuda")
    weight = torch.randn(128, device="cuda")

    with pytest.raises(ValueError, match="形状不匹配"):
        fused_add_rms_norm(x, residual, weight, EPS)
