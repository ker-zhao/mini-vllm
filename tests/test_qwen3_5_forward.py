"""测试 Qwen3.5 模型的 forward 方法和各组件"""

from pathlib import Path

import pytest
import torch

from minillm import load_model

# 测试使用的模型路径
QWEN3_5_PATH = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--Qwen--Qwen3.5-0.8B"
    / "snapshots"
    / "2fc06364715b967f1860aea9cf38778875588b17"
)


# 使用 pytest fixture 来共享模型实例，避免重复加载
@pytest.fixture(scope="module")
def qwen3_5_model():
    """加载 Qwen3.5 模型并在所有测试间共享"""
    if not QWEN3_5_PATH.exists():
        pytest.skip(f"Model not found at {QWEN3_5_PATH}")

    model = load_model(str(QWEN3_5_PATH), device="cuda")
    model.eval()
    yield model

    # 测试完成后释放内存
    del model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None


@pytest.mark.slow
def test_qwen3_5_forward_shape(qwen3_5_model):
    """测试 forward 输出形状"""
    model = qwen3_5_model

    batch_size = 2
    seq_length = 10
    vocab_size = model.config.vocab_size

    input_ids = torch.randint(0, vocab_size, (batch_size, seq_length), device="cuda")

    with torch.no_grad():
        logits, _ = model(input_ids)

    # 检查输出形状
    assert logits.shape == (
        batch_size,
        seq_length,
        vocab_size,
    ), f"Expected shape ({batch_size}, {seq_length}, {vocab_size}), got {logits.shape}"

    # 检查输出不是 NaN 或 Inf
    assert not torch.isnan(logits).any(), "Output contains NaN"
    assert not torch.isinf(logits).any(), "Output contains Inf"

    print("✓ Forward shape test passed")


@pytest.mark.slow
def test_qwen3_5_single_token(qwen3_5_model):
    """测试单个 token 推理"""
    model = qwen3_5_model
    vocab_size = model.config.vocab_size

    input_ids = torch.tensor([[1]], device="cuda")  # 单个 token

    with torch.no_grad():
        logits, _ = model(input_ids)

    assert logits.shape == (1, 1, vocab_size)

    # 获取下一个 token
    next_token = logits[0, -1, :].argmax()
    assert 0 <= next_token < vocab_size

    print(f"✓ Single token test passed (next token: {next_token.item()})")


@pytest.mark.slow
def test_qwen3_5_different_seq_lengths(qwen3_5_model):
    """测试不同序列长度"""
    model = qwen3_5_model
    vocab_size = model.config.vocab_size

    for seq_length in [1, 5, 10, 20]:
        input_ids = torch.randint(0, vocab_size, (1, seq_length), device="cuda")

        with torch.no_grad():
            logits, _ = model(input_ids)

        assert logits.shape == (1, seq_length, vocab_size), f"Failed for seq_length={seq_length}"

    print("✓ Different sequence lengths test passed")


@pytest.mark.slow
def test_qwen3_5_batch_processing(qwen3_5_model):
    """测试批处理"""
    model = qwen3_5_model
    vocab_size = model.config.vocab_size
    batch_size = 4
    seq_length = 8

    input_ids = torch.randint(0, vocab_size, (batch_size, seq_length), device="cuda")

    with torch.no_grad():
        logits, _ = model(input_ids)

    assert logits.shape == (batch_size, seq_length, vocab_size)

    print("✓ Batch processing test passed")


@pytest.mark.slow
def test_qwen3_5_kv_cache(qwen3_5_model):
    """测试 KV Cache 功能"""
    model = qwen3_5_model
    vocab_size = model.config.vocab_size

    # Prefill阶段
    input_ids = torch.randint(0, vocab_size, (1, 5), device="cuda")
    with torch.no_grad():
        logits1, cache = model(input_ids, use_cache=True)

    assert logits1.shape == (1, 5, vocab_size)
    assert cache is not None
    assert len(cache) == model.config.num_hidden_layers

    # Decode阶段：使用cache
    next_token = torch.randint(0, vocab_size, (1, 1), device="cuda")
    with torch.no_grad():
        logits2, cache2 = model(next_token, past_key_values=cache, use_cache=True)

    assert logits2.shape == (1, 1, vocab_size)
    assert cache2 is not None

    print("✓ KV Cache test passed")


@pytest.mark.slow
def test_qwen3_5_simple_generation(qwen3_5_model):
    """测试简单的自回归生成"""
    model = qwen3_5_model
    vocab_size = model.config.vocab_size

    # 从一个简单的 prompt 开始
    input_ids = torch.tensor([[1, 2, 3]], device="cuda")
    generated = []

    max_new_tokens = 5

    with torch.no_grad():
        current_ids = input_ids
        past_kv = None
        for _ in range(max_new_tokens):
            logits, past_kv = model(current_ids, past_key_values=past_kv, use_cache=True)
            next_token = logits[0, -1, :].argmax()
            generated.append(next_token.item())

            # 下一次只输入新token
            current_ids = next_token.unsqueeze(0).unsqueeze(0)

    # 检查生成的 tokens
    assert len(generated) == max_new_tokens
    assert all(0 <= token < vocab_size for token in generated)

    print(f"✓ Generation test passed (generated: {generated})")


@pytest.mark.slow
def test_qwen3_5_with_attention_mask(qwen3_5_model):
    """测试带 attention_mask 的情况"""
    model = qwen3_5_model
    vocab_size = model.config.vocab_size
    batch_size = 2
    seq_length = 10

    input_ids = torch.randint(0, vocab_size, (batch_size, seq_length), device="cuda")

    # 创建 attention_mask (第一个样本只关注前5个token)
    attention_mask = torch.ones((batch_size, seq_length), device="cuda")
    attention_mask[0, 5:] = 0  # mask 掉后半部分

    with torch.no_grad():
        logits, _ = model(input_ids, attention_mask=attention_mask)

    assert logits.shape == (batch_size, seq_length, vocab_size)

    print("✓ Attention mask test passed")


@pytest.mark.slow
def test_qwen3_5_layer_types(qwen3_5_model):
    """测试模型的层类型配置"""
    model = qwen3_5_model

    # 检查层类型
    linear_attn_count = sum(1 for layer in model.layers if hasattr(layer, "linear_attn"))
    full_attn_count = sum(1 for layer in model.layers if hasattr(layer, "self_attn"))

    assert linear_attn_count > 0, "应该包含 LinearAttention 层"
    assert full_attn_count > 0, "应该包含 FullAttention 层"
    assert linear_attn_count + full_attn_count == len(
        model.layers
    ), "每层应该是 LinearAttention 或 FullAttention"

    print(f"✓ Layer types test passed (Linear: {linear_attn_count}, Full: {full_attn_count})")


@pytest.mark.slow
def test_qwen3_5_rope_computation(qwen3_5_model):
    """测试 RoPE 计算"""
    model = qwen3_5_model

    batch_size = 2
    seq_length = 10
    device = torch.device("cuda")

    position_ids = torch.arange(0, seq_length, dtype=torch.long, device=device)
    position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)

    cos, sin = model._compute_rope(position_ids, device)

    # 检查形状
    assert cos.shape == (batch_size, seq_length, model.rotary_dim)
    assert sin.shape == (batch_size, seq_length, model.rotary_dim)

    # 检查值不是 NaN 或 Inf
    assert not torch.isnan(cos).any(), "RoPE cos contains NaN"
    assert not torch.isnan(sin).any(), "RoPE sin contains NaN"
    assert not torch.isinf(cos).any(), "RoPE cos contains Inf"
    assert not torch.isinf(sin).any(), "RoPE sin contains Inf"

    print("✓ RoPE computation test passed")


@pytest.mark.slow
def test_qwen3_5_causal_mask_generation(qwen3_5_model):
    """测试因果 mask 生成"""
    model = qwen3_5_model

    seq_length = 5
    device = torch.device("cuda")
    dtype = torch.float32

    mask = model._make_causal_mask(seq_length, seq_length, device, dtype)

    # 检查形状
    assert mask.shape == (1, 1, seq_length, seq_length)

    # 检查对角线及下方为0，上三角为-inf
    mask_2d = mask[0, 0]
    for i in range(seq_length):
        for j in range(seq_length):
            if j > i:
                assert mask_2d[i, j] == float(
                    "-inf"
                ), f"Upper triangle should be -inf at ({i}, {j})"
            else:
                assert mask_2d[i, j] == 0, f"Lower triangle should be 0 at ({i}, {j})"

    print("✓ Causal mask generation test passed")


@pytest.mark.slow
def test_qwen3_5_deterministic_output(qwen3_5_model):
    """测试在相同输入下输出的确定性"""
    model = qwen3_5_model
    vocab_size = model.config.vocab_size

    input_ids = torch.randint(0, vocab_size, (1, 10), device="cuda")

    # 运行两次
    with torch.no_grad():
        logits1, _ = model(input_ids)
        logits2, _ = model(input_ids)

    # 应该完全相同
    assert torch.allclose(logits1, logits2, atol=0), "相同输入应该产生相同输出"

    print("✓ Deterministic output test passed")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
