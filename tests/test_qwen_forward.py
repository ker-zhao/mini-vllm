"""测试 Qwen 模型的 forward 方法"""

import torch
from pathlib import Path
import sys

from mini_inference_engine.model_loader import load_model


# 测试使用的模型路径
QWEN_PATH = Path("/home/ker/code/models/Qwen2.5-1.5B-Instruct")


def test_qwen_forward_shape():
    """测试 forward 输出形状"""
    if not QWEN_PATH.exists():
        print(f"Model not found at {QWEN_PATH}, skipping test")
        return

    model = load_model(str(QWEN_PATH), device="cpu")
    model.eval()

    batch_size = 2
    seq_length = 10
    vocab_size = model.config.vocab_size

    input_ids = torch.randint(0, vocab_size, (batch_size, seq_length))

    with torch.no_grad():
        logits = model(input_ids)

    # 检查输出形状
    assert logits.shape == (batch_size, seq_length, vocab_size), \
        f"Expected shape ({batch_size}, {seq_length}, {vocab_size}), got {logits.shape}"

    # 检查输出不是 NaN 或 Inf
    assert not torch.isnan(logits).any(), "Output contains NaN"
    assert not torch.isinf(logits).any(), "Output contains Inf"

    print("✓ Forward shape test passed")


def test_single_token():
    """测试单个 token 推理"""
    if not QWEN_PATH.exists():
        print(f"Model not found at {QWEN_PATH}, skipping test")
        return

    model = load_model(str(QWEN_PATH), device="cpu")
    model.eval()
    vocab_size = model.config.vocab_size

    input_ids = torch.tensor([[1]])  # 单个 token

    with torch.no_grad():
        logits = model(input_ids)

    assert logits.shape == (1, 1, vocab_size)

    # 获取下一个 token
    next_token = logits[0, -1, :].argmax()
    assert 0 <= next_token < vocab_size

    print(f"✓ Single token test passed (next token: {next_token.item()})")


def test_different_seq_lengths():
    """测试不同序列长度"""
    if not QWEN_PATH.exists():
        print(f"Model not found at {QWEN_PATH}, skipping test")
        return

    model = load_model(str(QWEN_PATH), device="cpu")
    model.eval()
    vocab_size = model.config.vocab_size

    for seq_length in [1, 5, 10, 20]:
        input_ids = torch.randint(0, vocab_size, (1, seq_length))

        with torch.no_grad():
            logits = model(input_ids)

        assert logits.shape == (1, seq_length, vocab_size), \
            f"Failed for seq_length={seq_length}"

    print("✓ Different sequence lengths test passed")


def test_batch_processing():
    """测试批处理"""
    if not QWEN_PATH.exists():
        print(f"Model not found at {QWEN_PATH}, skipping test")
        return

    model = load_model(str(QWEN_PATH), device="cpu")
    model.eval()
    vocab_size = model.config.vocab_size
    batch_size = 4
    seq_length = 8

    input_ids = torch.randint(0, vocab_size, (batch_size, seq_length))

    with torch.no_grad():
        logits = model(input_ids)

    assert logits.shape == (batch_size, seq_length, vocab_size)

    print("✓ Batch processing test passed")


def test_simple_generation():
    """测试简单的自回归生成"""
    if not QWEN_PATH.exists():
        print(f"Model not found at {QWEN_PATH}, skipping test")
        return

    model = load_model(str(QWEN_PATH), device="cpu")
    model.eval()
    vocab_size = model.config.vocab_size

    # 从一个简单的 prompt 开始
    input_ids = torch.tensor([[1, 2, 3]])
    generated = []

    max_new_tokens = 5

    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits = model(input_ids)
            next_token = logits[0, -1, :].argmax()
            generated.append(next_token.item())

            # 添加新 token
            input_ids = torch.cat([
                input_ids,
                next_token.unsqueeze(0).unsqueeze(0)
            ], dim=1)

    # 检查生成的 tokens
    assert len(generated) == max_new_tokens
    assert all(0 <= token < vocab_size for token in generated)

    print(f"✓ Generation test passed (generated: {generated})")


def test_with_attention_mask():
    """测试带 attention_mask 的情况"""
    if not QWEN_PATH.exists():
        print(f"Model not found at {QWEN_PATH}, skipping test")
        return

    model = load_model(str(QWEN_PATH), device="cpu")
    model.eval()
    vocab_size = model.config.vocab_size
    batch_size = 2
    seq_length = 10

    input_ids = torch.randint(0, vocab_size, (batch_size, seq_length))

    # 创建 attention_mask (第一个样本只关注前5个token)
    attention_mask = torch.ones((batch_size, seq_length))
    attention_mask[0, 5:] = 0  # mask 掉后半部分

    with torch.no_grad():
        logits = model(input_ids, attention_mask=attention_mask)

    assert logits.shape == (batch_size, seq_length, vocab_size)

    print("✓ Attention mask test passed")


def test_rope_application():
    """测试 RoPE 应用"""
    if not QWEN_PATH.exists():
        print(f"Model not found at {QWEN_PATH}, skipping test")
        return

    model = load_model(str(QWEN_PATH), device="cpu")

    batch_size = 1
    num_heads = model.config.num_attention_heads
    seq_length = 10
    head_dim = model.config.hidden_size // num_heads

    q = torch.randn(batch_size, num_heads, seq_length, head_dim)
    k = torch.randn(batch_size, num_heads, seq_length, head_dim)
    position_ids = torch.arange(seq_length).unsqueeze(0)

    q_rot, k_rot = model._apply_rotary_pos_emb(q, k, position_ids)

    # 检查形状不变
    assert q_rot.shape == q.shape
    assert k_rot.shape == k.shape

    # 检查值确实变化了
    assert not torch.allclose(q, q_rot)
    assert not torch.allclose(k, k_rot)

    print("✓ RoPE application test passed")


def test_causal_mask_generation():
    """测试因果 mask 生成"""
    if not QWEN_PATH.exists():
        print(f"Model not found at {QWEN_PATH}, skipping test")
        return

    model = load_model(str(QWEN_PATH), device="cpu")

    seq_length = 5
    device = torch.device("cpu")

    mask = model._make_causal_mask(seq_length, device)

    # 检查形状
    assert mask.shape == (1, 1, seq_length, seq_length)

    # 检查对角线及下方为0，上三角为-inf
    mask_2d = mask[0, 0]
    for i in range(seq_length):
        for j in range(seq_length):
            if j > i:
                assert mask_2d[i, j] == float('-inf'), \
                    f"Upper triangle should be -inf at ({i}, {j})"
            else:
                assert mask_2d[i, j] == 0, \
                    f"Lower triangle should be 0 at ({i}, {j})"

    print("✓ Causal mask generation test passed")


if __name__ == "__main__":
    if not QWEN_PATH.exists():
        print(f"Error: Model not found at {QWEN_PATH}")
        sys.exit(1)

    print("=" * 60)
    print("Testing Qwen2 Model Forward Implementation")
    print("=" * 60)

    test_qwen_forward_shape()
    test_single_token()
    test_different_seq_lengths()
    test_batch_processing()
    test_simple_generation()
    test_with_attention_mask()
    test_rope_application()
    test_causal_mask_generation()

    print("\n" + "=" * 60)
    print("All tests passed! ✓")
    print("=" * 60)

