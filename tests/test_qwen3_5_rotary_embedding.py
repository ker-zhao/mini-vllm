import pytest
import torch

from minillm.layers.rotary_embedding import (
    Qwen3_5TextRotaryEmbedding,
    apply_rotary_pos_emb,
    rotate_half,
)


def test_rotate_half():
    """测试 rotate_half 函数"""
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    result = rotate_half(x)

    # 预期结果：[-3.0, -4.0, 1.0, 2.0]
    expected = torch.tensor([[-3.0, -4.0, 1.0, 2.0]])

    assert torch.allclose(result, expected), f"Expected {expected}, got {result}"


def test_apply_rotary_pos_emb_shape():
    """测试 apply_rotary_pos_emb 输出形状"""
    batch_size = 2
    num_heads = 4
    seq_len = 8
    head_dim = 64
    rotary_dim = 16  # partial rotary: 25% of 64

    q = torch.randn(batch_size, num_heads, seq_len, head_dim)
    k = torch.randn(batch_size, num_heads, seq_len, head_dim)
    cos = torch.randn(batch_size, seq_len, rotary_dim)
    sin = torch.randn(batch_size, seq_len, rotary_dim)

    q_embed, k_embed = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)

    assert q_embed.shape == q.shape, f"Expected shape {q.shape}, got {q_embed.shape}"
    assert k_embed.shape == k.shape, f"Expected shape {k.shape}, got {k_embed.shape}"


def test_apply_rotary_pos_emb_partial():
    """测试部分旋转（partial rotary）"""
    batch_size = 1
    num_heads = 2
    seq_len = 4
    head_dim = 8
    rotary_dim = 4  # 只旋转一半

    q = torch.randn(batch_size, num_heads, seq_len, head_dim)
    k = torch.randn(batch_size, num_heads, seq_len, head_dim)
    cos = torch.randn(batch_size, seq_len, rotary_dim)
    sin = torch.randn(batch_size, seq_len, rotary_dim)

    q_embed, k_embed = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)

    # 检查未旋转的部分保持不变
    assert torch.allclose(
        q_embed[..., rotary_dim:], q[..., rotary_dim:]
    ), "Non-rotary dimensions should remain unchanged"
    assert torch.allclose(
        k_embed[..., rotary_dim:], k[..., rotary_dim:]
    ), "Non-rotary dimensions should remain unchanged"


def test_rotary_embedding_init():
    """测试 Qwen3_5TextRotaryEmbedding 初始化"""
    head_dim = 128
    max_pos = 2048
    base = 10000.0
    partial_factor = 0.25

    rope = Qwen3_5TextRotaryEmbedding(
        dim=head_dim,
        max_position_embeddings=max_pos,
        base=base,
        partial_rotary_factor=partial_factor,
    )

    assert rope.dim == head_dim
    assert rope.max_position_embeddings == max_pos
    assert rope.base == base
    assert rope.partial_rotary_factor == partial_factor
    assert rope.rotary_dim == int(head_dim * partial_factor)

    # 检查 inv_freq 的形状
    expected_inv_freq_len = rope.rotary_dim // 2
    assert (
        rope.inv_freq.shape[0] == expected_inv_freq_len
    ), f"Expected inv_freq length {expected_inv_freq_len}, got {rope.inv_freq.shape[0]}"


def test_rotary_embedding_forward():
    """测试 RoPE 前向传播"""
    batch_size = 2
    seq_len = 8
    head_dim = 64
    partial_factor = 0.25

    rope = Qwen3_5TextRotaryEmbedding(
        dim=head_dim,
        partial_rotary_factor=partial_factor,
    )

    x = torch.randn(batch_size, seq_len, head_dim)
    position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)

    cos, sin = rope(x, position_ids)

    # 检查输出形状
    expected_rotary_dim = int(head_dim * partial_factor)
    assert cos.shape == (
        batch_size,
        seq_len,
        expected_rotary_dim,
    ), f"Expected cos shape {(batch_size, seq_len, expected_rotary_dim)}, got {cos.shape}"
    assert sin.shape == (
        batch_size,
        seq_len,
        expected_rotary_dim,
    ), f"Expected sin shape {(batch_size, seq_len, expected_rotary_dim)}, got {sin.shape}"

    # 检查数据类型
    assert cos.dtype == x.dtype, "cos should have same dtype as input"
    assert sin.dtype == x.dtype, "sin should have same dtype as input"


def test_rotary_embedding_position_independence():
    """测试不同位置的 RoPE 编码是否不同"""
    batch_size = 1
    seq_len = 4
    head_dim = 32

    rope = Qwen3_5TextRotaryEmbedding(dim=head_dim, partial_rotary_factor=0.5)

    x = torch.randn(batch_size, seq_len, head_dim)
    position_ids = torch.arange(seq_len).unsqueeze(0)

    cos, sin = rope(x, position_ids)

    # 不同位置的编码应该不同
    assert not torch.allclose(
        cos[:, 0, :], cos[:, 1, :]
    ), "Position 0 and 1 should have different encodings"
    assert not torch.allclose(
        sin[:, 0, :], sin[:, 1, :]
    ), "Position 0 and 1 should have different encodings"


def test_rotary_embedding_dtype_preservation():
    """测试 RoPE 是否保持输入数据类型"""
    head_dim = 64
    rope = Qwen3_5TextRotaryEmbedding(dim=head_dim)

    batch_size = 2
    seq_len = 4
    position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)

    # 测试 float32
    x_fp32 = torch.randn(batch_size, seq_len, head_dim, dtype=torch.float32)
    cos_fp32, sin_fp32 = rope(x_fp32, position_ids)
    assert cos_fp32.dtype == torch.float32
    assert sin_fp32.dtype == torch.float32

    # 测试 float16
    x_fp16 = torch.randn(batch_size, seq_len, head_dim, dtype=torch.float16)
    cos_fp16, sin_fp16 = rope(x_fp16, position_ids)
    assert cos_fp16.dtype == torch.float16
    assert sin_fp16.dtype == torch.float16


def test_apply_rotary_full_integration():
    """集成测试：RoPE 生成 + 应用"""
    batch_size = 2
    num_heads = 4
    seq_len = 8
    head_dim = 64
    partial_factor = 0.25

    # 创建 RoPE
    rope = Qwen3_5TextRotaryEmbedding(
        dim=head_dim,
        partial_rotary_factor=partial_factor,
    )

    # 生成 cos/sin
    x = torch.randn(batch_size, seq_len, head_dim)
    position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
    cos, sin = rope(x, position_ids)

    # 创建 q 和 k
    q = torch.randn(batch_size, num_heads, seq_len, head_dim)
    k = torch.randn(batch_size, num_heads, seq_len, head_dim)

    # 应用 RoPE
    q_embed, k_embed = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)

    # 检查形状
    assert q_embed.shape == q.shape
    assert k_embed.shape == k.shape

    # 检查未旋转部分保持不变
    rotary_dim = int(head_dim * partial_factor)
    assert torch.allclose(q_embed[..., rotary_dim:], q[..., rotary_dim:])
    assert torch.allclose(k_embed[..., rotary_dim:], k[..., rotary_dim:])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
