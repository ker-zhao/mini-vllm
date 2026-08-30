import pytest
import torch

from minillm.config.qwen3_5_config import Qwen3_5Config
from minillm.layers.gdn_attention import (
    Qwen3_5GatedDeltaNet,
    Qwen3_5RMSNormGated,
    l2norm,
    torch_chunk_gated_delta_rule,
)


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

    output, kv_cache = gdn(hidden_states)

    # 检查输出形状
    assert output.shape == (
        batch_size,
        seq_len,
        hidden_size,
    ), f"Expected shape {(batch_size, seq_len, hidden_size)}, got {output.shape}"

    # 检查 kv_cache（递归状态）
    assert kv_cache is not None
    # kv_cache 形状: [batch, num_heads, k_dim, v_dim]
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
    output_2, new_kv_cache = gdn(hidden_states_2, kv_cache=kv_cache)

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

    # 检查输出形状（注意：输出格式是 [batch, num_heads, seq_len, head_dim]）
    assert output.shape == (
        batch_size,
        num_heads,
        seq_len,
        head_dim,
    ), f"Expected shape {(batch_size, num_heads, seq_len, head_dim)}, got {output.shape}"

    # 检查最终状态
    # 注意：由于在函数内部进行了转置，final_state 的维度可能不同
    # 实际上 final_state 形状是 [batch, num_heads * groups, k_dim, v_dim]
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
    # 注意：输出格式是 [batch, num_heads, seq_len, head_dim]
    assert output.shape[2] == seq_len, f"Expected seq_len {seq_len}, got {output.shape[2]}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
