import pytest
import torch

from minillm.config.qwen3_5_config import Qwen3_5Config
from minillm.models.qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5ForCausalLM,
    Qwen3_5Model,
)


def create_small_config():
    """创建一个小型测试配置"""
    return Qwen3_5Config(
        vocab_size=1000,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,  # 2 linear + 2 full attention
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=512,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
    )


def test_decoder_layer_init():
    """测试 DecoderLayer 初始化"""
    config = create_small_config()

    # 测试 linear attention 层
    layer_linear = Qwen3_5DecoderLayer(config, layer_idx=0)
    assert layer_linear.block_type == "linear_attention"
    assert hasattr(layer_linear, "linear_attn")

    # 测试 full attention 层
    layer_full = Qwen3_5DecoderLayer(config, layer_idx=3)
    assert layer_full.block_type == "full_attention"
    assert hasattr(layer_full, "self_attn")


def test_decoder_layer_forward():
    """测试 DecoderLayer 前向传播"""
    config = create_small_config()
    batch_size = 2
    seq_len = 8
    hidden_size = config.hidden_size

    # 测试 linear attention 层
    layer_linear = Qwen3_5DecoderLayer(config, layer_idx=0)
    hidden_states = torch.randn(batch_size, seq_len, hidden_size)

    output, kv_cache = layer_linear(hidden_states)

    assert output.shape == (batch_size, seq_len, hidden_size)
    assert kv_cache is not None

    # 测试 full attention 层
    layer_full = Qwen3_5DecoderLayer(config, layer_idx=3)

    # 生成位置编码
    from minillm.layers.rotary_embedding import Qwen3_5TextRotaryEmbedding

    rope = Qwen3_5TextRotaryEmbedding(dim=config.head_dim, partial_rotary_factor=0.25)
    position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
    cos, sin = rope(hidden_states, position_ids)

    output, kv_cache = layer_full(hidden_states, position_embeddings=(cos, sin))

    assert output.shape == (batch_size, seq_len, hidden_size)
    assert kv_cache is not None


def test_qwen3_5_model_init():
    """测试 Qwen3_5Model 初始化"""
    config = create_small_config()
    model = Qwen3_5Model(config)

    assert len(model.layers) == config.num_hidden_layers
    assert model.vocab_size == config.vocab_size
    assert model.hidden_size == config.hidden_size


def test_qwen3_5_model_forward():
    """测试 Qwen3_5Model 前向传播"""
    config = create_small_config()
    model = Qwen3_5Model(config)

    batch_size = 2
    seq_len = 16
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

    # 不使用 KV cache
    hidden_states, kv_caches = model(input_ids)

    assert hidden_states.shape == (batch_size, seq_len, config.hidden_size)
    assert len(kv_caches) == config.num_hidden_layers

    # 使用 KV cache（增量生成）
    next_token = torch.randint(0, config.vocab_size, (batch_size, 1))
    hidden_states_2, new_kv_caches = model(next_token, kv_caches=kv_caches)

    assert hidden_states_2.shape == (batch_size, 1, config.hidden_size)
    assert len(new_kv_caches) == config.num_hidden_layers


def test_qwen3_5_for_causal_lm_init():
    """测试 Qwen3_5ForCausalLM 初始化"""
    config = create_small_config()
    model = Qwen3_5ForCausalLM(config)

    assert hasattr(model, "model")
    assert hasattr(model, "lm_head")
    assert model.lm_head.out_features == config.vocab_size


def test_qwen3_5_for_causal_lm_forward():
    """测试 Qwen3_5ForCausalLM 前向传播"""
    config = create_small_config()
    model = Qwen3_5ForCausalLM(config)

    batch_size = 2
    seq_len = 16
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

    logits, kv_caches = model(input_ids)

    assert logits.shape == (batch_size, seq_len, config.vocab_size)
    assert len(kv_caches) == config.num_hidden_layers

    # 检查 logits 不包含 NaN 或 Inf
    assert not torch.isnan(logits).any()
    assert not torch.isinf(logits).any()


def test_qwen3_5_generation():
    """测试 Qwen3_5ForCausalLM 生成"""
    config = create_small_config()
    model = Qwen3_5ForCausalLM(config)
    model.eval()

    batch_size = 1
    seq_len = 8
    max_new_tokens = 10

    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

    generated_ids = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=1.0,
    )

    assert generated_ids.shape == (batch_size, seq_len + max_new_tokens)
    assert torch.all(generated_ids >= 0)
    assert torch.all(generated_ids < config.vocab_size)


def test_qwen3_5_tie_embeddings():
    """测试权重共享"""
    config = create_small_config()
    config.tie_word_embeddings = True

    model = Qwen3_5ForCausalLM(config)

    # 检查权重是否共享
    assert model.lm_head.weight is model.model.embed_tokens.weight


def test_qwen3_5_mixed_layers():
    """测试混合层（linear + full attention）的正确性"""
    config = create_small_config()
    model = Qwen3_5Model(config)

    # 检查层类型配置
    for idx, layer in enumerate(model.layers):
        expected_type = config.layer_types[idx]
        assert (
            layer.block_type == expected_type
        ), f"Layer {idx} should be {expected_type}, got {layer.block_type}"


def test_qwen3_5_batch_independence():
    """测试批次独立性"""
    config = create_small_config()
    model = Qwen3_5ForCausalLM(config)
    model.eval()

    seq_len = 16

    # 单独处理
    input_1 = torch.randint(0, config.vocab_size, (1, seq_len))
    input_2 = torch.randint(0, config.vocab_size, (1, seq_len))

    with torch.no_grad():
        logits_1, _ = model(input_1)
        logits_2, _ = model(input_2)

    # 批量处理
    input_batch = torch.cat([input_1, input_2], dim=0)
    with torch.no_grad():
        logits_batch, _ = model(input_batch)

    # 检查结果一致性
    assert torch.allclose(logits_batch[0], logits_1[0], atol=1e-5)
    assert torch.allclose(logits_batch[1], logits_2[0], atol=1e-5)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
