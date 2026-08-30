import pytest
import torch

from minillm.layers.rms_norm import Qwen3_5RMSNorm


def test_rms_norm_forward():
    """测试 RMSNorm 的前向传播"""
    batch_size = 2
    seq_len = 4
    dim = 8

    # 创建 RMSNorm
    rms_norm = Qwen3_5RMSNorm(dim=dim, eps=1e-6)

    # 创建测试输入
    x = torch.randn(batch_size, seq_len, dim)

    # 前向传播
    output = rms_norm(x)

    # 检查输出形状
    assert output.shape == x.shape, f"Expected shape {x.shape}, got {output.shape}"

    # 检查输出不包含 NaN 或 Inf
    assert not torch.isnan(output).any(), "Output contains NaN"
    assert not torch.isinf(output).any(), "Output contains Inf"


def test_rms_norm_variance():
    """测试 RMSNorm 是否正确归一化方差"""
    dim = 16
    rms_norm = Qwen3_5RMSNorm(dim=dim, eps=1e-6)

    # 设置 weight 为 0（默认值），这样 (1 + weight) = 1
    x = torch.randn(10, dim) * 5.0  # 较大的方差

    output = rms_norm(x)

    # 计算输出的 RMS（应该接近 1.0）
    rms = torch.sqrt(torch.mean(output.float() ** 2, dim=-1))

    # 因为 weight=0，所以 RMS 应该接近 1.0
    assert torch.allclose(
        rms, torch.ones_like(rms), atol=1e-5
    ), f"RMS should be close to 1.0, got {rms}"


def test_rms_norm_weight_effect():
    """测试 weight 参数的效果"""
    dim = 8
    rms_norm = Qwen3_5RMSNorm(dim=dim, eps=1e-6)

    # 手动设置 weight
    with torch.no_grad():
        rms_norm.weight.fill_(0.5)  # (1 + 0.5) = 1.5 的缩放

    x = torch.randn(4, dim)

    # 计算归一化后的输出（应该被缩放 1.5 倍）
    normalized = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    expected = normalized * 1.5

    output = rms_norm(x)

    # 检查是否正确缩放
    assert torch.allclose(output, expected, atol=1e-5), "Weight scaling not applied correctly"


def test_rms_norm_dtype_preservation():
    """测试 RMSNorm 是否保持输入数据类型"""
    dim = 8
    rms_norm = Qwen3_5RMSNorm(dim=dim)

    # 测试 float32
    x_fp32 = torch.randn(2, dim, dtype=torch.float32)
    output_fp32 = rms_norm(x_fp32)
    assert output_fp32.dtype == torch.float32, "Should preserve float32"

    # 测试 float16
    x_fp16 = torch.randn(2, dim, dtype=torch.float16)
    output_fp16 = rms_norm(x_fp16)
    assert output_fp16.dtype == torch.float16, "Should preserve float16"


def test_rms_norm_batch_independence():
    """测试批次间的独立性"""
    dim = 8
    rms_norm = Qwen3_5RMSNorm(dim=dim)

    # 创建两个不同的输入
    x1 = torch.randn(1, dim)
    x2 = torch.randn(1, dim)

    # 分别归一化
    out1 = rms_norm(x1)
    out2 = rms_norm(x2)

    # 合并后归一化
    x_batch = torch.cat([x1, x2], dim=0)
    out_batch = rms_norm(x_batch)

    # 检查结果是否一致
    assert torch.allclose(
        out_batch[0], out1[0], atol=1e-6
    ), "Batch processing should be independent"
    assert torch.allclose(
        out_batch[1], out2[0], atol=1e-6
    ), "Batch processing should be independent"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
