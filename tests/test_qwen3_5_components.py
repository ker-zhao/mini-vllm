"""
Qwen3.5 组件单元测试

包含：
- Attention 和 MLP 组件测试
- Rotary Embedding 测试
- RMS Norm 测试
- Gated DeltaNet (GDN) 测试

这些测试验证各个独立组件的功能正确性
"""

import pytest
import torch

from minivllm.config import Qwen3_5Config
from minivllm.layers.attention_utils import repeat_kv
from minivllm.layers.gdn_attention import (
    Qwen3_5GatedDeltaNet,
    Qwen3_5RMSNormGated,
    l2norm,
    torch_chunk_gated_delta_rule,
)
from minivllm.layers.mlp import SwiGLU_MLP
from minivllm.layers.rms_norm import Qwen3_5RMSNorm
from minivllm.layers.rotary_embedding import (
    Qwen3_5TextRotaryEmbedding,
    apply_rotary_pos_emb,
    rotate_half,
)
from minivllm.models.qwen3_5.attention import Qwen3_5Attention

# ============================================================================
# Attention 和 MLP 组件测试
# ============================================================================


def test_repeat_kv():
    """测试 repeat_kv 函数"""
    batch = 2
    num_kv_heads = 2
    seq_len = 4
    head_dim = 64
    n_rep = 4

    x = torch.randn(batch, num_kv_heads, seq_len, head_dim)
    result = repeat_kv(x, n_rep)

    expected_shape = (batch, num_kv_heads * n_rep, seq_len, head_dim)
    assert result.shape == expected_shape, f"Expected shape {expected_shape}, got {result.shape}"

    # 检查重复是否正确
    for i in range(num_kv_heads):
        for j in range(n_rep):
            assert torch.allclose(result[:, i * n_rep + j], x[:, i]), (
                f"KV head {i} repeat {j} should match original"
            )


def test_repeat_kv_no_repeat():
    """测试 n_rep=1 时 repeat_kv 返回原始张量"""
    x = torch.randn(2, 4, 8, 64)
    result = repeat_kv(x, 1)
    assert torch.equal(result, x), "n_rep=1 should return original tensor"


def test_attention_init():
    """测试 Qwen3_5Attention 初始化"""
    config = Qwen3_5Config(
        hidden_size=512,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
    )

    attn = Qwen3_5Attention(config, layer_idx=0)

    assert attn.num_heads == 8
    assert attn.num_key_value_heads == 2
    assert attn.head_dim == 64
    assert attn.num_key_value_groups == 4


def test_attention_forward_shape():
    """测试 Attention 前向传播输出形状"""
    batch_size = 2
    seq_len = 8
    hidden_size = 512
    num_heads = 8
    num_kv_heads = 2
    head_dim = 64

    config = Qwen3_5Config(
        hidden_size=hidden_size,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        partial_rotary_factor=0.25,
    )

    attn = Qwen3_5Attention(config, layer_idx=0)

    # 创建输入
    hidden_states = torch.randn(batch_size, seq_len, hidden_size)

    # 生成位置编码
    rope = Qwen3_5TextRotaryEmbedding(
        dim=head_dim,
        partial_rotary_factor=config.partial_rotary_factor,
    )
    position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
    cos, sin = rope(hidden_states, position_ids)

    # 前向传播
    output, kv_cache = attn(hidden_states, (cos, sin))

    # 检查输出形状
    assert output.shape == (
        batch_size,
        seq_len,
        hidden_size,
    ), f"Expected output shape {(batch_size, seq_len, hidden_size)}, got {output.shape}"

    # 检查 KV cache
    assert kv_cache is not None
    key_cache, value_cache = kv_cache
    assert key_cache.shape == (batch_size, num_kv_heads, seq_len, head_dim)
    assert value_cache.shape == (batch_size, num_kv_heads, seq_len, head_dim)


def test_attention_with_kv_cache():
    """测试使用 KV cache 的增量生成"""
    batch_size = 1
    seq_len = 4
    hidden_size = 256
    num_heads = 4
    num_kv_heads = 2
    head_dim = 64

    config = Qwen3_5Config(
        hidden_size=hidden_size,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        partial_rotary_factor=0.25,
    )

    attn = Qwen3_5Attention(config, layer_idx=0)
    rope = Qwen3_5TextRotaryEmbedding(
        dim=head_dim,
        partial_rotary_factor=config.partial_rotary_factor,
    )

    # 第一次前向传播（prefill）
    hidden_states_1 = torch.randn(batch_size, seq_len, hidden_size)
    position_ids_1 = torch.arange(seq_len).unsqueeze(0)
    cos_1, sin_1 = rope(hidden_states_1, position_ids_1)

    output_1, kv_cache = attn(hidden_states_1, (cos_1, sin_1))

    # 第二次前向传播（使用 cache，生成下一个 token）
    hidden_states_2 = torch.randn(batch_size, 1, hidden_size)
    position_ids_2 = torch.tensor([[seq_len]])
    cos_2, sin_2 = rope(hidden_states_2, position_ids_2)

    output_2, new_kv_cache = attn(hidden_states_2, (cos_2, sin_2), past_key_value=kv_cache)

    # 检查输出形状
    assert output_2.shape == (batch_size, 1, hidden_size)

    # 检查新 cache 的序列长度增加了
    new_key_cache, new_value_cache = new_kv_cache
    assert new_key_cache.shape[2] == seq_len + 1
    assert new_value_cache.shape[2] == seq_len + 1


def test_attention_causal_mask():
    """测试因果掩码是否生效"""
    batch_size = 1
    seq_len = 4
    hidden_size = 128
    num_heads = 2
    head_dim = 64

    config = Qwen3_5Config(
        hidden_size=hidden_size,
        num_attention_heads=num_heads,
        num_key_value_heads=num_heads,
        head_dim=head_dim,
    )

    attn = Qwen3_5Attention(config, layer_idx=0)
    rope = Qwen3_5TextRotaryEmbedding(dim=head_dim)

    hidden_states = torch.randn(batch_size, seq_len, hidden_size)
    position_ids = torch.arange(seq_len).unsqueeze(0)
    cos, sin = rope(hidden_states, position_ids)

    # 创建因果掩码
    causal_mask = torch.triu(torch.ones(seq_len, seq_len) * float("-inf"), diagonal=1)
    causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, seq_len]

    output, _ = attn(hidden_states, (cos, sin), attention_mask=causal_mask)

    assert output.shape == (batch_size, seq_len, hidden_size)


def test_mlp_init():
    """测试 MLP 初始化"""
    config = Qwen3_5Config(
        hidden_size=512,
        intermediate_size=1536,
        hidden_act="silu",
    )

    mlp = SwiGLU_MLP(
        config.hidden_size, config.intermediate_size, config.hidden_act, parallel=False
    )

    assert mlp.hidden_size == 512
    assert mlp.intermediate_size == 1536


def test_mlp_forward_shape():
    """测试 MLP 前向传播输出形状"""
    batch_size = 2
    seq_len = 8
    hidden_size = 512
    intermediate_size = 1536

    config = Qwen3_5Config(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        hidden_act="silu",
    )

    mlp = SwiGLU_MLP(
        config.hidden_size, config.intermediate_size, config.hidden_act, parallel=False
    )

    x = torch.randn(batch_size, seq_len, hidden_size)
    output = mlp(x)

    assert output.shape == (
        batch_size,
        seq_len,
        hidden_size,
    ), f"Expected shape {(batch_size, seq_len, hidden_size)}, got {output.shape}"


def test_mlp_swiglu_mechanism():
    """测试 SwiGLU 门控机制"""
    config = Qwen3_5Config(
        hidden_size=64,
        intermediate_size=128,
        hidden_act="silu",
    )

    mlp = SwiGLU_MLP(
        config.hidden_size, config.intermediate_size, config.hidden_act, parallel=False
    )

    # 设置固定权重以便测试
    with torch.no_grad():
        mlp.gate_proj.weight.fill_(0.1)
        mlp.up_proj.weight.fill_(0.2)
        mlp.down_proj.weight.fill_(0.3)

    x = torch.ones(1, 1, 64)
    output = mlp(x)

    # 检查输出不是 NaN 或 Inf
    assert not torch.isnan(output).any()
    assert not torch.isinf(output).any()


def test_mlp_different_activations():
    """测试不同的激活函数"""
    for act_fn in ["silu", "gelu", "relu"]:
        config = Qwen3_5Config(
            hidden_size=64,
            intermediate_size=128,
            hidden_act=act_fn,
        )

        mlp = SwiGLU_MLP(
            config.hidden_size, config.intermediate_size, config.hidden_act, parallel=False
        )
        x = torch.randn(2, 4, 64)
        output = mlp(x)

        assert output.shape == x.shape, f"Failed for activation {act_fn}"


# ============================================================================
# Rotary Embedding 测试
# ============================================================================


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
    assert torch.allclose(q_embed[..., rotary_dim:], q[..., rotary_dim:]), (
        "Non-rotary dimensions should remain unchanged"
    )
    assert torch.allclose(k_embed[..., rotary_dim:], k[..., rotary_dim:]), (
        "Non-rotary dimensions should remain unchanged"
    )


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
    assert rope.inv_freq.shape[0] == expected_inv_freq_len, (
        f"Expected inv_freq length {expected_inv_freq_len}, got {rope.inv_freq.shape[0]}"
    )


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
    assert not torch.allclose(cos[:, 0, :], cos[:, 1, :]), (
        "Position 0 and 1 should have different encodings"
    )
    assert not torch.allclose(sin[:, 0, :], sin[:, 1, :]), (
        "Position 0 and 1 should have different encodings"
    )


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


# ============================================================================
# RMS Norm 测试
# ============================================================================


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
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-5), (
        f"RMS should be close to 1.0, got {rms}"
    )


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
    assert torch.allclose(out_batch[0], out1[0], atol=1e-6), (
        "Batch processing should be independent"
    )
    assert torch.allclose(out_batch[1], out2[0], atol=1e-6), (
        "Batch processing should be independent"
    )


# ============================================================================
# Gated DeltaNet (GDN) 测试
# ============================================================================


def test_l2norm():
    """测试 L2 归一化"""
    x = torch.tensor([[3.0, 4.0]])  # 长度为 5
    result = l2norm(x, dim=-1)

    # 归一化后的长度应该接近 1
    norm = torch.sqrt((result * result).sum(-1))
    assert torch.allclose(norm, torch.ones_like(norm), atol=1e-5)


def test_rms_norm_gated_init():
    """测试门控 RMSNorm 初始化"""
    hidden_size = 64
    norm = Qwen3_5RMSNormGated(hidden_size, eps=1e-6)

    assert norm.weight.shape == (hidden_size,)
    assert norm.variance_epsilon == 1e-6


def test_rms_norm_gated_forward():
    """测试门控 RMSNorm 前向传播"""
    batch_size = 2
    seq_len = 4
    hidden_size = 64

    norm = Qwen3_5RMSNormGated(hidden_size)

    hidden_states = torch.randn(batch_size, seq_len, hidden_size)
    gate = torch.randn(batch_size, seq_len, hidden_size)

    output = norm(hidden_states, gate)

    assert output.shape == hidden_states.shape
    assert not torch.isnan(output).any()
    assert not torch.isinf(output).any()


def test_gated_delta_net_init():
    """测试 GatedDeltaNet 初始化"""
    config = Qwen3_5Config(
        hidden_size=512,
        linear_num_value_heads=8,
        linear_num_key_heads=4,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
    )

    gdn = Qwen3_5GatedDeltaNet(config, layer_idx=0)

    assert gdn.num_v_heads == 8
    assert gdn.num_k_heads == 4
    assert gdn.head_k_dim == 64
    assert gdn.head_v_dim == 64


def test_gated_delta_net_forward_shape():
    """测试 GatedDeltaNet 前向传播输出形状"""
    batch_size = 2
    seq_len = 16
    hidden_size = 256

    config = Qwen3_5Config(
        hidden_size=hidden_size,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
    )

    gdn = Qwen3_5GatedDeltaNet(config, layer_idx=0)

    hidden_states = torch.randn(batch_size, seq_len, hidden_size)

    output, (conv_state, kv_cache) = gdn(hidden_states)

    # 检查输出形状
    assert output.shape == (
        batch_size,
        seq_len,
        hidden_size,
    ), f"Expected shape {(batch_size, seq_len, hidden_size)}, got {output.shape}"

    # 检查 kv_cache（(conv_state, recurrent_state)）
    assert conv_state is not None
    # conv_state 形状: [batch, conv_dim, kernel_size - 1]
    assert conv_state.shape == (batch_size, gdn.conv_dim, config.linear_conv_kernel_dim - 1)
    # recurrent_state 形状: [batch, num_heads, k_dim, v_dim]
    assert kv_cache is not None
    assert kv_cache.shape[0] == batch_size
    assert kv_cache.shape[1] == config.linear_num_value_heads


def test_gated_delta_net_with_cache():
    """测试使用递归状态的增量生成"""
    batch_size = 1
    seq_len_1 = 8
    seq_len_2 = 1
    hidden_size = 128

    config = Qwen3_5Config(
        hidden_size=hidden_size,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
    )

    gdn = Qwen3_5GatedDeltaNet(config, layer_idx=0)

    # 第一次前向传播
    hidden_states_1 = torch.randn(batch_size, seq_len_1, hidden_size)
    output_1, kv_cache = gdn(hidden_states_1)

    assert output_1.shape == (batch_size, seq_len_1, hidden_size)
    assert kv_cache is not None

    # 第二次前向传播（使用 cache）
    hidden_states_2 = torch.randn(batch_size, seq_len_2, hidden_size)
    output_2, new_kv_cache = gdn(hidden_states_2, past_key_value=kv_cache)

    assert output_2.shape == (batch_size, seq_len_2, hidden_size)
    assert new_kv_cache is not None


def test_torch_chunk_gated_delta_rule_basic():
    """测试 chunk_gated_delta_rule 核心算法"""
    batch_size = 2
    num_heads = 4
    seq_len = 16
    head_dim = 32

    query = torch.randn(batch_size, num_heads, seq_len, head_dim)
    key = torch.randn(batch_size, num_heads, seq_len, head_dim)
    value = torch.randn(batch_size, num_heads, seq_len, head_dim)
    g = torch.randn(batch_size, num_heads, seq_len) * -1  # 负数作为衰减
    beta = torch.sigmoid(torch.randn(batch_size, num_heads, seq_len))

    output, final_state = torch_chunk_gated_delta_rule(
        query,
        key,
        value,
        g,
        beta,
        chunk_size=8,
        output_final_state=True,
    )

    # 检查输出形状
    assert output.shape == (
        batch_size,
        num_heads,
        seq_len,
        head_dim,
    ), f"Expected shape {(batch_size, num_heads, seq_len, head_dim)}, got {output.shape}"

    # 检查最终状态
    assert final_state is not None
    assert final_state.shape[0] == batch_size
    assert final_state.shape[2] == head_dim
    assert final_state.shape[3] == head_dim

    # 检查没有 NaN 或 Inf
    assert not torch.isnan(output).any(), "Output contains NaN"
    assert not torch.isinf(output).any(), "Output contains Inf"


def test_torch_chunk_gated_delta_rule_with_padding():
    """测试需要填充的序列长度"""
    batch_size = 1
    num_heads = 2
    seq_len = 10  # 不是 chunk_size 的倍数
    head_dim = 16
    chunk_size = 8

    query = torch.randn(batch_size, num_heads, seq_len, head_dim)
    key = torch.randn(batch_size, num_heads, seq_len, head_dim)
    value = torch.randn(batch_size, num_heads, seq_len, head_dim)
    g = torch.randn(batch_size, num_heads, seq_len) * -1
    beta = torch.sigmoid(torch.randn(batch_size, num_heads, seq_len))

    output, _ = torch_chunk_gated_delta_rule(
        query,
        key,
        value,
        g,
        beta,
        chunk_size=chunk_size,
        output_final_state=False,
    )

    # 输出长度应该等于原始序列长度（去除填充）
    assert output.shape[2] == seq_len, f"Expected seq_len {seq_len}, got {output.shape[2]}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
