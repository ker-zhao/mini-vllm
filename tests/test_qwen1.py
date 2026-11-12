"""
Qwen1 模型综合测试

包含：
- Forward Pass 测试：测试模型前向传播的各个方面
- 模型加载测试：验证 Model Loader 的功能
- 语义质量测试：验证生成文本的质量和意义
"""

import json
from pathlib import Path

import pytest
import torch

from minivllm.engine import Engine
from minivllm.scheduler import SchedulerConfig
from minivllm.sequence import GenerationRequest
from minivllm.tokenizer import TokenizerWrapper

# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture(scope="module")
def tokenizer(qwen1_model_path):
    """加载 tokenizer"""
    return TokenizerWrapper(qwen1_model_path)


@pytest.fixture(scope="module")
def engine(qwen1_model, tokenizer):
    """创建 Engine（走与 HTTP 服务相同的调度 + 前向路径）"""
    config = SchedulerConfig(
        eos_token_id=tokenizer.eos_token_id,
        max_num_seqs=4,
        max_model_len=2048,
        enable_paged_attention=True,
    )
    return Engine(qwen1_model, config, device="cuda", model_config=qwen1_model.config)


@pytest.fixture(scope="module")
def test_cases():
    """加载语义测试用例"""
    test_cases_file = Path(__file__).parent / "fixtures" / "semantic_test_cases.json"
    if not test_cases_file.exists():
        pytest.skip(f"Test cases file not found at {test_cases_file}")

    with test_cases_file.open(encoding="utf-8") as f:
        data = json.load(f)
    return data["test_cases"]


# ============================================================================
# Forward Pass 测试
# ============================================================================


@pytest.mark.slow
def test_qwen_forward_shape(qwen1_model):
    """测试 forward 输出形状"""
    model = qwen1_model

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
def test_single_token(qwen1_model):
    """测试单个 token 推理"""
    model = qwen1_model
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
def test_different_seq_lengths(qwen1_model):
    """测试不同序列长度"""
    model = qwen1_model
    vocab_size = model.config.vocab_size

    for seq_length in [1, 5, 10, 20]:
        input_ids = torch.randint(0, vocab_size, (1, seq_length), device="cuda")

        with torch.no_grad():
            logits, _ = model(input_ids)

        assert logits.shape == (1, seq_length, vocab_size), f"Failed for seq_length={seq_length}"

    print("✓ Different sequence lengths test passed")


@pytest.mark.slow
def test_batch_processing(qwen1_model):
    """测试批处理"""
    model = qwen1_model
    vocab_size = model.config.vocab_size
    batch_size = 4
    seq_length = 8

    input_ids = torch.randint(0, vocab_size, (batch_size, seq_length), device="cuda")

    with torch.no_grad():
        logits, _ = model(input_ids)

    assert logits.shape == (batch_size, seq_length, vocab_size)

    print("✓ Batch processing test passed")


@pytest.mark.slow
def test_simple_generation(qwen1_model):
    """测试简单的自回归生成"""
    model = qwen1_model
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
def test_with_attention_mask(qwen1_model):
    """测试带 attention_mask 的情况"""
    model = qwen1_model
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
def test_rope_application(qwen1_model):
    """测试 RoPE 应用"""
    model = qwen1_model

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
def test_causal_mask_generation(qwen1_model):
    """测试因果 mask 生成"""
    model = qwen1_model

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
                assert mask_2d[i, j] == float("-inf"), (
                    f"Upper triangle should be -inf at ({i}, {j})"
                )
            else:
                assert mask_2d[i, j] == 0, f"Lower triangle should be 0 at ({i}, {j})"

    print("✓ Causal mask generation test passed")


# ============================================================================
# 模型加载测试
# ============================================================================


@pytest.mark.slow
@pytest.mark.integration
def test_end_to_end_model_loading(qwen1_model, qwen1_model_path):
    """端到端测试：加载模型并验证"""
    model = qwen1_model

    print(f"测试路径: {qwen1_model_path}")
    print("模型加载成功！")
    print(f"模型类型: {type(model).__name__}")

    # 验证参数数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"总参数量: {total_params:,} ({total_params / 1e9:.2f}B)")
    assert total_params > 0, "模型参数数量应该大于0"

    # 验证权重已加载（不是全零）
    if hasattr(model, "embed_tokens"):
        embed_sum = model.embed_tokens.weight.sum().item()
        embed_name = "embed_tokens"
    elif hasattr(model, "wte"):
        embed_sum = model.wte.weight.sum().item()
        embed_name = "wte"
    else:
        embed_sum = 0
        embed_name = "unknown"

    print(f"{embed_name}权重和: {embed_sum:.4f}")
    assert abs(embed_sum) > 1e-6, "权重可能未正确加载（接近零）"

    # 检查第一层的权重
    if hasattr(model, "layers"):
        first_layer = model.layers[0]
    elif hasattr(model, "h"):
        first_layer = model.h[0]
    else:
        first_layer = None

    if first_layer:
        # 尝试不同的权重名称
        if hasattr(first_layer, "self_attn") and hasattr(first_layer.self_attn, "c_attn"):
            first_layer_weight = first_layer.self_attn.c_attn.weight.sum().item()
            layer_name = "self_attn.c_attn"
        elif hasattr(first_layer, "self_attn_q_proj"):
            first_layer_weight = first_layer.self_attn_q_proj.weight.sum().item()
            layer_name = "self_attn_q_proj"
        elif hasattr(first_layer, "attn_c_attn"):
            first_layer_weight = first_layer.attn_c_attn.weight.sum().item()
            layer_name = "attn_c_attn"
        else:
            first_layer_weight = 0
            layer_name = "unknown"
        print(f"第一层{layer_name}权重和: {first_layer_weight:.4f}")
        assert abs(first_layer_weight) > 1e-6, "第一层权重可能未正确加载"


# ============================================================================
# 语义质量测试 - 辅助函数
# ============================================================================


def check_no_excessive_repetition(text: str, max_repeat: int = 5) -> tuple[bool, str]:
    """
    检查文本中是否有过度重复的字符或词

    Args:
        text: 要检查的文本
        max_repeat: 允许的最大连续重复次数

    Returns:
        (是否通过, 错误信息)
    """
    # 检查单字符重复（如"的的的的的"）
    for i in range(len(text) - max_repeat):
        if len(set(text[i : i + max_repeat + 1])) == 1:
            return False, f"发现过度重复的字符: '{text[i]}' 重复了 {max_repeat + 1} 次"

    # 检查短词重复（2-3个字符）
    for word_len in [2, 3]:
        for i in range(len(text) - word_len * max_repeat):
            word = text[i : i + word_len]
            window = text[i : i + word_len * (max_repeat + 1)]
            if window == word * (max_repeat + 1):
                return False, f"发现过度重复的词: '{word}' 重复了 {max_repeat + 1} 次"

    return True, ""


def check_has_meaningful_content(text: str) -> tuple[bool, str]:
    """
    检查文本是否包含有意义的内容

    Args:
        text: 要检查的文本

    Returns:
        (是否通过, 错误信息)
    """
    if not text or len(text.strip()) == 0:
        return False, "生成的文本为空"

    # 检查是否全是标点或特殊字符
    text_cleaned = "".join(c for c in text if c.isalnum())
    if len(text_cleaned) < len(text) * 0.3:  # 至少30%应该是字母数字
        return False, "文本中字母数字字符占比太低，可能是乱码"

    return True, ""


def check_token_diversity(token_ids: list[int], min_unique_ratio: float = 0.3) -> tuple[bool, str]:
    """
    检查生成的token是否有足够的多样性

    Args:
        token_ids: token ID列表
        min_unique_ratio: 最小的唯一token比例

    Returns:
        (是否通过, 错误信息)
    """
    if len(token_ids) == 0:
        return False, "没有生成任何token"

    unique_tokens = len(set(token_ids))
    diversity = unique_tokens / len(token_ids)

    if diversity < min_unique_ratio:
        return False, f"Token多样性太低: {diversity:.2%} (阈值: {min_unique_ratio:.2%})"

    return True, ""


# ============================================================================
# 语义质量测试
# ============================================================================


@pytest.mark.slow
@pytest.mark.semantic
def test_semantic_quality_golden_samples(engine, tokenizer, test_cases):
    """
    语义质量测试：使用黄金样本验证生成文本是否有意义

    这个测试使用预定义的测试用例，检查模型是否能生成符合预期的文本
    """
    failed_cases = []

    for test_case in test_cases:
        name = test_case["name"]
        prompt = test_case["prompt"]
        max_tokens = test_case.get("max_tokens", 10)
        temperature = test_case.get("temperature", 0.0)
        expected_contains = test_case.get("expected_contains", [])
        description = test_case.get("description", "")

        print(f"\n{'=' * 60}")
        print(f"测试用例: {name}")
        print(f"描述: {description}")
        print(f"Prompt: {prompt}")

        # 生成文本
        prompt_ids = torch.tensor(tokenizer.encode(prompt))
        request = GenerationRequest(
            prompt=prompt,
            prompt_token_ids=prompt_ids,
            max_tokens=max_tokens,
            temperature=temperature,
        )

        sequence = engine.generate(request)
        generated_text = tokenizer.decode(sequence.generated_token_ids)
        full_text = tokenizer.decode(sequence.all_token_ids.tolist())

        print(f"生成的文本: {generated_text}")
        print(f"完整文本: {full_text}")

        # 检查预期内容（只要包含其中一个即可）
        found = any(expected in full_text for expected in expected_contains)

        if not found:
            error_msg = f"预期包含以下任意一个: {expected_contains}，但都未找到"
            failed_cases.append({"name": name, "errors": [error_msg], "generated": full_text})
            print(f"❌ 失败: {error_msg}")
        else:
            matched = [exp for exp in expected_contains if exp in full_text]
            print(f"✅ 通过（匹配到: {matched}）")

    # 汇总结果
    if failed_cases:
        print(f"\n{'=' * 60}")
        print(f"失败的测试用例 ({len(failed_cases)}/{len(test_cases)}):")
        for case in failed_cases:
            print(f"\n  {case['name']}:")
            for error in case["errors"]:
                print(f"    - {error}")
            print(f"    生成: {case['generated']}")

        pytest.fail(f"{len(failed_cases)}/{len(test_cases)} 个语义测试用例失败")


@pytest.mark.slow
@pytest.mark.semantic
def test_basic_quality_checks(engine, tokenizer):
    """
    基础质量检查：检测明显的生成问题（重复、乱码等）

    这个测试不依赖预定义的答案，而是检查基本的质量指标
    """
    test_prompts = [
        "今天天气很好，",
        "人工智能是",
        "Python编程语言",
    ]

    for prompt in test_prompts:
        print(f"\n{'=' * 60}")
        print(f"Prompt: {prompt}")

        prompt_ids = torch.tensor(tokenizer.encode(prompt))
        request = GenerationRequest(
            prompt=prompt,
            prompt_token_ids=prompt_ids,
            max_tokens=20,
            temperature=0.0,
        )

        sequence = engine.generate(request)
        generated_text = tokenizer.decode(sequence.generated_token_ids)

        print(f"生成的文本: {generated_text}")

        # 执行各项检查
        checks = [
            check_has_meaningful_content(generated_text),
            check_no_excessive_repetition(generated_text),
            check_token_diversity(sequence.generated_token_ids),
        ]

        errors = []
        for passed, error_msg in checks:
            if not passed:
                errors.append(error_msg)
                print(f"❌ {error_msg}")
            else:
                print("✅ 检查通过")

        if errors:
            pytest.fail(
                f"Prompt '{prompt}' 的生成文本未通过质量检查:\n"
                + "\n".join(f"  - {e}" for e in errors)
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
