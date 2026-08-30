import pytest
import torch

from minillm.config.qwen3_5_config import Qwen3_5Config
from minillm.layers.rotary_embedding import Qwen3_5TextRotaryEmbedding
from minillm.models.qwen3_5.attention import Qwen3_5Attention, repeat_kv
from minillm.models.qwen3_5.mlp import Qwen3_5MLP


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
            assert torch.allclose(
                result[:, i * n_rep + j], x[:, i]
            ), f"KV head {i} repeat {j} should match original"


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

    output_2, new_kv_cache = attn(hidden_states_2, (cos_2, sin_2), kv_cache=kv_cache)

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

    mlp = Qwen3_5MLP(config)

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

    mlp = Qwen3_5MLP(config)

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

    mlp = Qwen3_5MLP(config)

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

        mlp = Qwen3_5MLP(config)
        x = torch.randn(2, 4, 64)
        output = mlp(x)

        assert output.shape == x.shape, f"Failed for activation {act_fn}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
