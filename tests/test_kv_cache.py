"""Qwen3.5 传统 KV cache 的形状与内容。

Qwen3.5 含 GDN 线性注意力层，无法分页（`supports_paged_attention = False`），
因此这里的 cache 是每层一份连续张量：

- full_attention 层：(key, value)，形状 [1, num_kv_heads, seq, head_dim]
- linear_attention 层：(conv_state, recurrent_state)

PagedAttention 的对照测试在 `tests/test_qwen1_paged_attention.py`（Qwen1 走那条路径）。
"""

import pytest
import torch

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"),
    pytest.mark.slow,
]


@pytest.fixture(scope="module")
def model(qwen35_model):
    """复用 session 级已加载权重，避免重复占显存"""
    return qwen35_model


def _first_full_attention_layer(model) -> int:
    return next(
        idx for idx, layer in enumerate(model.model.layers) if layer.block_type == "full_attention"
    )


def _first_linear_attention_layer(model) -> int:
    return next(
        idx
        for idx, layer in enumerate(model.model.layers)
        if layer.block_type == "linear_attention"
    )


def test_prefill_fills_cache_for_all_layers(model):
    """prefill 后每层都产出 cache，形状与配置一致"""
    config = model.config
    prefill_len = 3
    input_ids = torch.randint(0, config.vocab_size, (1, prefill_len), device="cuda")

    with torch.no_grad():
        logits, past_key_values = model(input_ids)

    assert logits.shape == (1, prefill_len, config.vocab_size)
    assert len(past_key_values) == config.num_hidden_layers

    full_idx = _first_full_attention_layer(model)
    key, value = past_key_values[full_idx]
    assert key.shape == (1, config.num_key_value_heads, prefill_len, config.head_dim)
    assert value.shape == key.shape

    linear_idx = _first_linear_attention_layer(model)
    conv_state, recurrent_state = past_key_values[linear_idx]
    assert conv_state.shape[0] == 1
    assert recurrent_state.dim() == 4  # [batch, heads, head_dim, value_head_dim]


def test_decode_appends_one_position(model):
    """decode 一步后 full_attention 层的 cache 长度 +1"""
    config = model.config
    prefill_len = 3
    full_idx = _first_full_attention_layer(model)

    input_ids = torch.randint(0, config.vocab_size, (1, prefill_len), device="cuda")
    with torch.no_grad():
        logits, past = model(input_ids)
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)

        logits_2, past_2 = model(next_token, past_key_values=past)

    assert logits_2.shape == (1, 1, config.vocab_size)
    assert past_2[full_idx][0].shape[2] == prefill_len + 1
    # 已缓存的前缀不应被 decode 重写
    assert torch.equal(past_2[full_idx][0][:, :, :prefill_len], past[full_idx][0])


def test_incremental_decode_matches_full_forward(model):
    """分步 decode 的 logits 与一次性前向一致（cache 被正确复用的判据）

    容差按 logits 尺度归一：fp16 下两条路径的累加顺序不同，实测相对误差
    ~1e-3；若 cache 被写错位置，误差会是量级 1 的整段偏离。
    """
    config = model.config
    prefill_len = 6

    input_ids = torch.randint(0, config.vocab_size, (1, prefill_len), device="cuda")
    with torch.no_grad():
        logits, past = model(input_ids)
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        logits_decode, _ = model(next_token, past_key_values=past)

        full_ids = torch.cat([input_ids, next_token], dim=1)
        logits_full, _ = model(full_ids)

    decode_last = logits_decode[:, -1, :]
    full_last = logits_full[:, -1, :]
    scale = max(full_last.abs().max().item(), 1.0)
    rel_diff = (decode_last - full_last).abs().max().item() / scale

    assert rel_diff < 5e-3, f"decode 与整段前向的相对差异过大: {rel_diff:.2e}"
    assert decode_last.argmax().item() == full_last.argmax().item()


def test_cache_has_no_nan(model):
    """cache 里不应出现 NaN —— 出现即说明写入位置或 dtype 错了"""
    config = model.config
    input_ids = torch.randint(0, config.vocab_size, (1, 4), device="cuda")

    with torch.no_grad():
        _, past_key_values = model(input_ids)

    for layer_idx, layer_cache in enumerate(past_key_values):
        for part in layer_cache:
            assert not torch.isnan(part).any(), f"layer {layer_idx} 的 cache 含 NaN"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
