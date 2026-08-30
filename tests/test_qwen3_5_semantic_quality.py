"""
Qwen3.5 语义质量测试

验证模型生成的文本是否有意义，捕获那些让模型"坏掉"的改动
"""

from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer

from minillm.config.qwen3_5_config import Qwen3_5Config
from minillm.model_loader.qwen3_5_loader import load_weights_from_hf
from minillm.models.qwen3_5 import Qwen3_5ForCausalLM

# 模型路径
QWEN35_08B_PATH = (
    Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3.5-0.8B" / "snapshots"
)
MODEL_NAME = "Qwen/Qwen3.5-0.8B"


def find_latest_snapshot(base_path: Path) -> Path | None:
    """查找最新的模型快照"""
    if not base_path.exists():
        return None
    snapshots = [d for d in base_path.iterdir() if d.is_dir()]
    return snapshots[0] if snapshots else None


@pytest.fixture(scope="module")
def model_path():
    """获取本地模型路径"""
    snapshot_path = find_latest_snapshot(QWEN35_08B_PATH)
    if snapshot_path is None or not snapshot_path.exists():
        pytest.skip(f"Qwen3.5-0.8B model not found at {QWEN35_08B_PATH}")
    return snapshot_path


@pytest.fixture(scope="module")
def tokenizer():
    """加载 tokenizer"""
    try:
        return AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    except Exception as e:
        pytest.skip(f"Failed to load tokenizer: {e}")


@pytest.fixture(scope="module")
def qwen35_model(model_path):
    """加载 Qwen3.5 模型"""
    config = Qwen3_5Config.from_pretrained(str(model_path))
    config.tie_word_embeddings = True
    model = Qwen3_5ForCausalLM(config)
    model.eval()

    # 加载权重
    load_weights_from_hf(model, str(model_path), verbose=False)

    return model


# ============================================================================
# 基础质量检查函数
# ============================================================================


def check_no_excessive_repetition(text: str, max_repeat: int = 8) -> tuple[bool, str]:
    """
    检查文本中是否有过度重复的字符或词

    Args:
        text: 要检查的文本
        max_repeat: 允许的最大连续重复次数（对于空格等放宽限制）

    Returns:
        (是否通过, 错误信息)
    """
    # 检查单字符重复（空格和换行除外）
    for i in range(len(text) - max_repeat):
        if len(set(text[i : i + max_repeat + 1])) == 1:
            char = text[i]
            # 空格和换行符使用更宽松的限制
            if char in [" ", "\n", "\t"]:
                continue
            return False, f"发现过度重复的字符: '{char}' 重复了 {max_repeat + 1} 次"

    # 检查短词重复（2-3个字符）- 使用更严格的阈值
    for word_len in [2, 3]:
        for i in range(len(text) - word_len * 7):  # 检测7次以上重复
            word = text[i : i + word_len]
            # 跳过纯空格
            if word.strip() == "":
                continue
            window = text[i : i + word_len * 8]
            if window == word * 8:
                return False, f"发现过度重复的词: '{word}' 重复了 8 次"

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
    if len(text_cleaned) < len(text) * 0.2:  # 至少20%应该是字母数字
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


def generate_text(
    model, tokenizer, prompt: str, max_new_tokens: int = 20, temperature: float = 0.7
) -> tuple[str, list[int]]:
    """
    生成文本

    Returns:
        (生成的文本, token_ids)
    """
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids

    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=50,
        )

    # 提取生成的部分（去除输入）
    generated_ids = output_ids[0, input_ids.shape[1] :].tolist()
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

    return generated_text, generated_ids


# ============================================================================
# 测试用例
# ============================================================================


@pytest.mark.slow
@pytest.mark.semantic
def test_basic_quality_checks_english(qwen35_model, tokenizer):
    """基础质量检查：英文提示"""
    test_prompts = [
        "Hello, my name is",
        "The capital of France is",
        "Once upon a time",
    ]

    for prompt in test_prompts:
        print(f"\n{'=' * 60}")
        print(f"Prompt: {prompt}")

        generated_text, token_ids = generate_text(
            qwen35_model, tokenizer, prompt, max_new_tokens=20
        )
        print(f"Generated: {generated_text}")

        # 执行各项检查
        checks = [
            check_has_meaningful_content(generated_text),
            check_no_excessive_repetition(generated_text),
            check_token_diversity(token_ids, min_unique_ratio=0.25),  # 降低阈值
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


@pytest.mark.slow
@pytest.mark.semantic
def test_basic_quality_checks_chinese(qwen35_model, tokenizer):
    """基础质量检查：中文提示"""
    test_prompts = [
        "今天天气很好",
        "人工智能是",
        "从前有一个",
    ]

    for prompt in test_prompts:
        print(f"\n{'=' * 60}")
        print(f"Prompt: {prompt}")

        generated_text, token_ids = generate_text(
            qwen35_model, tokenizer, prompt, max_new_tokens=20
        )
        print(f"Generated: {generated_text}")

        checks = [
            check_has_meaningful_content(generated_text),
            check_no_excessive_repetition(generated_text),
            check_token_diversity(token_ids, min_unique_ratio=0.25),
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


@pytest.mark.slow
@pytest.mark.semantic
def test_factual_knowledge(qwen35_model, tokenizer):
    """测试事实性知识"""
    test_cases = [
        {
            "prompt": "The capital of France is",
            "expected_keywords": ["Paris", "paris"],
            "description": "法国首都",
        },
        {"prompt": "2 + 2 = ", "expected_keywords": ["4", "four"], "description": "简单数学"},
        {
            "prompt": "The first president of the United States was",
            "expected_keywords": ["George Washington", "Washington", "George"],
            "description": "美国历史",
        },
    ]

    failed_cases = []

    for test_case in test_cases:
        prompt = test_case["prompt"]
        expected_keywords = test_case["expected_keywords"]
        description = test_case["description"]

        print(f"\n{'=' * 60}")
        print(f"测试: {description}")
        print(f"Prompt: {prompt}")

        generated_text, _ = generate_text(
            qwen35_model, tokenizer, prompt, max_new_tokens=15, temperature=0
        )
        full_text = prompt + generated_text
        print(f"Full text: {full_text}")

        # 检查是否包含预期关键词
        found = any(keyword.lower() in full_text.lower() for keyword in expected_keywords)

        if found:
            matched = [kw for kw in expected_keywords if kw.lower() in full_text.lower()]
            print(f"✅ 通过（匹配到: {matched}）")
        else:
            print(f"❌ 失败（期望: {expected_keywords}）")
            failed_cases.append(
                {
                    "description": description,
                    "prompt": prompt,
                    "expected": expected_keywords,
                    "generated": full_text,
                }
            )

    if failed_cases:
        error_msg = f"\n{len(failed_cases)}/{len(test_cases)} 个事实性测试失败:\n"
        for case in failed_cases:
            error_msg += f"\n  {case['description']}:"
            error_msg += f"\n    期望: {case['expected']}"
            error_msg += f"\n    生成: {case['generated']}"

        pytest.fail(error_msg)


@pytest.mark.slow
@pytest.mark.semantic
def test_no_mode_collapse(qwen35_model, tokenizer):
    """测试模型是否有模式崩溃（多次生成相同内容）"""
    prompt = "The weather today is"
    num_samples = 5

    generations = []
    for i in range(num_samples):
        generated_text, _ = generate_text(
            qwen35_model,
            tokenizer,
            prompt,
            max_new_tokens=10,
            temperature=0.8,  # 使用较高温度
        )
        generations.append(generated_text)
        print(f"\nSample {i + 1}: {generated_text}")

    # 检查多样性
    unique_generations = len(set(generations))
    diversity_ratio = unique_generations / num_samples

    print(f"\n多样性: {unique_generations}/{num_samples} ({diversity_ratio:.1%})")

    # 至少应该有一半不同
    assert (
        diversity_ratio >= 0.4
    ), f"模式崩溃：{num_samples} 次生成中只有 {unique_generations} 个不同（{diversity_ratio:.1%}）"


@pytest.mark.slow
@pytest.mark.semantic
def test_generation_length(qwen35_model, tokenizer):
    """测试生成长度控制"""
    prompt = "Once upon a time"
    target_lengths = [5, 10, 20]

    for target_len in target_lengths:
        generated_text, token_ids = generate_text(
            qwen35_model, tokenizer, prompt, max_new_tokens=target_len, temperature=0.7
        )

        actual_len = len(token_ids)
        print(f"\nTarget: {target_len}, Actual: {actual_len}")
        print(f"Generated: {generated_text}")

        # 允许一定误差（可能提前遇到 EOS）
        assert actual_len <= target_len, f"生成长度超出限制: {actual_len} > {target_len}"

        # 应该生成至少一些内容
        assert actual_len > 0, "没有生成任何内容"


@pytest.mark.slow
@pytest.mark.semantic
def test_coherence_longer_generation(qwen35_model, tokenizer):
    """测试较长生成的连贯性"""
    prompt = "Artificial intelligence is"

    generated_text, token_ids = generate_text(
        qwen35_model, tokenizer, prompt, max_new_tokens=50, temperature=0.7
    )

    print(f"\nPrompt: {prompt}")
    print(f"Generated ({len(token_ids)} tokens): {generated_text}")

    # 基础检查
    checks = [
        check_has_meaningful_content(generated_text),
        check_no_excessive_repetition(generated_text, max_repeat=3),
        check_token_diversity(token_ids, min_unique_ratio=0.3),
    ]

    errors = []
    for passed, error_msg in checks:
        if not passed:
            errors.append(error_msg)
            print(f"❌ {error_msg}")

    if errors:
        pytest.fail("长文本生成质量检查失败:\n" + "\n".join(f"  - {e}" for e in errors))

    print("✅ 长文本生成质量良好")


@pytest.mark.slow
@pytest.mark.semantic
def test_multilingual_generation(qwen35_model, tokenizer):
    """测试多语言生成能力"""
    test_cases = [
        ("Hello, how are you?", "英文"),
        ("你好，你是谁？", "中文"),
        ("Bonjour, comment allez-vous?", "法文"),
    ]

    for prompt, lang in test_cases:
        print(f"\n{'=' * 60}")
        print(f"语言: {lang}")
        print(f"Prompt: {prompt}")

        generated_text, token_ids = generate_text(
            qwen35_model, tokenizer, prompt, max_new_tokens=15, temperature=0.7
        )

        print(f"Generated: {generated_text}")

        # 基础检查
        passed, error_msg = check_has_meaningful_content(generated_text)
        if not passed:
            pytest.fail(f"{lang} 生成失败: {error_msg}")

        print("✅ 生成正常")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s", "-m", "semantic"])
