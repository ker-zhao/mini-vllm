"""测试 Qwen 模型的 forward 方法"""

from pathlib import Path

import pytest
import torch

from minillm import load_model

# 测试使用的模型路径（使用环境变量或跳过测试）
QWEN_PATH = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--Qwen--Qwen-1_8B"
    / "snapshots"
    / "fa6e214ccbbc6a55235c26ef406355b6bfdf5eed"
)


# 使用 pytest fixture 来共享模型实例，避免重复加载
@pytest.fixture(scope="module")
def qwen_model():
    """加载 Qwen 模型并在所有测试间共享"""
    if not QWEN_PATH.exists():
        pytest.skip(f"Model not found at {QWEN_PATH}")

    model = load_model(str(QWEN_PATH), device="cuda")
    model.eval()
    yield model

    # 测试完成后释放内存
    del model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None


@pytest.mark.slow
def test_qwen_forward_shape(qwen_model):
    """测试 forward 输出形状"""
    model = qwen_model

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
def test_single_token(qwen_model):
    """测试单个 token 推理"""
    model = qwen_model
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
def test_different_seq_lengths(qwen_model):
    """测试不同序列长度"""
    model = qwen_model
    vocab_size = model.config.vocab_size

    for seq_length in [1, 5, 10, 20]:
        input_ids = torch.randint(0, vocab_size, (1, seq_length), device="cuda")

        with torch.no_grad():
            logits, _ = model(input_ids)

        assert logits.shape == (1, seq_length, vocab_size), f"Failed for seq_length={seq_length}"

    print("✓ Different sequence lengths test passed")


@pytest.mark.slow
def test_batch_processing(qwen_model):
    """测试批处理"""
    model = qwen_model
    vocab_size = model.config.vocab_size
    batch_size = 4
    seq_length = 8

    input_ids = torch.randint(0, vocab_size, (batch_size, seq_length), device="cuda")

    with torch.no_grad():
        logits, _ = model(input_ids)

    assert logits.shape == (batch_size, seq_length, vocab_size)

    print("✓ Batch processing test passed")


@pytest.mark.slow
def test_simple_generation(qwen_model):
    """测试简单的自回归生成"""
    model = qwen_model
    vocab_size = model.config.vocab_size

    # 从一个简单的 prompt 开始
    input_ids = torch.tensor([[1, 2, 3]], device="cuda")
    generated = []

    max_new_tokens = 5

    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits, _ = model(input_ids)
            next_token = logits[0, -1, :].argmax()
            generated.append(next_token.item())

            # 添加新 token
            input_ids = torch.cat([input_ids, next_token.unsqueeze(0).unsqueeze(0)], dim=1)

    # 检查生成的 tokens
    assert len(generated) == max_new_tokens
    assert all(0 <= token < vocab_size for token in generated)

    print(f"✓ Generation test passed (generated: {generated})")


@pytest.mark.slow
def test_with_attention_mask(qwen_model):
    """测试带 attention_mask 的情况"""
    model = qwen_model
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
def test_rope_application(qwen_model):
    """测试 RoPE 应用"""
    model = qwen_model

    batch_size = 1
    num_heads = model.config.num_attention_heads
    seq_length = 10
    head_dim = model.config.hidden_size // num_heads

    q = torch.randn(batch_size, num_heads, seq_length, head_dim, device="cuda")
    k = torch.randn(batch_size, num_heads, seq_length, head_dim, device="cuda")

    q_rot, k_rot = model._apply_rotary_pos_emb(q, k)

    # 检查形状不变
    assert q_rot.shape == q.shape
    assert k_rot.shape == k.shape

    # 检查值确实变化了
    assert not torch.allclose(q, q_rot)
    assert not torch.allclose(k, k_rot)

    print("✓ RoPE application test passed")


@pytest.mark.slow
def test_causal_mask_generation(qwen_model):
    """测试因果 mask 生成"""
    model = qwen_model

    seq_length = 5
    device = torch.device("cuda")

    # 新签名：_make_causal_mask(query_length, key_length, device)
    mask = model._make_causal_mask(seq_length, seq_length, device)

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


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
