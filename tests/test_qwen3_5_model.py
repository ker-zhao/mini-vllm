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
    hidden_states_2, new_kv_caches = model(next_token, past_key_values=kv_caches)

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
        assert layer.block_type == expected_type, (
            f"Layer {idx} should be {expected_type}, got {layer.block_type}"
        )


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


def test_supports_paged_attention_declaration():
    """测试 PagedAttention 能力声明"""
    from minillm.models.base_model import BaseModel

    assert issubclass(Qwen3_5ForCausalLM, BaseModel)
    # GDN 线性注意力层持有 recurrent state，无法分页
    assert Qwen3_5ForCausalLM.supports_paged_attention is False


def test_incremental_forward_matches_full_forward():
    """分步 prefill+decode 与一次性 prefill 的 logits 应一致

    覆盖两个 decode 路径的正确性：
    - position_ids 需要从 past 长度推导偏移（RoPE 位置正确）
    - GDN 的 conv_state 需要在 decode 时保留卷积历史
    """
    torch.manual_seed(42)
    config = create_small_config()
    model = Qwen3_5ForCausalLM(config)
    model.eval()

    prefill_len = 6  # 大于 1，覆盖 prefill；分步覆盖 decode
    input_ids = torch.randint(0, config.vocab_size, (1, prefill_len))

    with torch.no_grad():
        # 分步：prefill n + decode 1
        logits_step, past_key_values = model(input_ids)
        next_token = logits_step[:, -1, :].argmax(dim=-1, keepdim=True)
        logits_decode, past_key_values = model(next_token, past_key_values=past_key_values)

        # 一次性：prefill n+1
        full_ids = torch.cat([input_ids, next_token], dim=1)
        logits_full, _ = model(full_ids)

    # 最后一个位置的 logits 应一致（RoPE 位置和卷积历史都正确才有此结果）
    assert torch.allclose(logits_decode[:, -1, :], logits_full[:, -1, :], atol=1e-4), (
        f"max diff: {(logits_decode[:, -1, :] - logits_full[:, -1, :]).abs().max().item()}"
    )


def test_short_prefill_conv_state_roundtrip():
    """prefill 长度小于卷积核时 conv_state 的往返也应正确"""
    torch.manual_seed(7)
    config = create_small_config()
    model = Qwen3_5ForCausalLM(config)
    model.eval()

    # prefill 长度 2 < conv_kernel_size 4，conv_state 需要补零参与
    prefill_len = 2
    input_ids = torch.randint(0, config.vocab_size, (1, prefill_len))

    with torch.no_grad():
        logits_step, past_key_values = model(input_ids)
        next_token = logits_step[:, -1, :].argmax(dim=-1, keepdim=True)
        logits_decode, _ = model(next_token, past_key_values=past_key_values)

        full_ids = torch.cat([input_ids, next_token], dim=1)
        logits_full, _ = model(full_ids)

    assert torch.allclose(logits_decode[:, -1, :], logits_full[:, -1, :], atol=1e-4), (
        f"max diff: {(logits_decode[:, -1, :] - logits_full[:, -1, :]).abs().max().item()}"
    )

    # 线性注意力层的 cache 应为 (conv_state, recurrent_state)
    linear_cache = past_key_values[0]
    conv_state, recurrent_state = linear_cache
    assert conv_state.shape == (1, model.model.layers[0].linear_attn.conv_dim, 3)
    assert recurrent_state.dim() == 4


def test_use_cache_false_returns_none():
    """use_cache=False 时不返回 KV cache（与 Qwen1 约定一致）"""
    config = create_small_config()
    model = Qwen3_5ForCausalLM(config)
    model.eval()

    input_ids = torch.randint(0, config.vocab_size, (1, 4))
    with torch.no_grad():
        _, past_key_values = model(input_ids, use_cache=False)

    assert past_key_values is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
