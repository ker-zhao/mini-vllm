"""
Qwen3.5模型语义质量测试：验证模型生成的文本是否有意义

这个测试的目标是验证Qwen3.5模型能否生成有意义的文本
"""

import json
from pathlib import Path

import pytest
import torch

from minillm import load_model
from minillm.generation import GenerationRequest, Generator
from minillm.tokenizer import TokenizerWrapper

# Qwen3.5模型路径
QWEN3_5_PATH = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--Qwen--Qwen3.5-0.8B"
    / "snapshots"
    / "2fc06364715b967f1860aea9cf38778875588b17"
)

# 测试用例文件
TEST_CASES_FILE = Path(__file__).parent / "fixtures" / "qwen3_5_semantic_test_cases.json"


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture(scope="module")
def qwen3_5_model():
    """加载 Qwen3.5 模型"""
    if not QWEN3_5_PATH.exists():
        pytest.skip(f"Model not found at {QWEN3_5_PATH}")

    model = load_model(str(QWEN3_5_PATH), device="cuda")
    model.eval()
    yield model

    del model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None


@pytest.fixture(scope="module")
def tokenizer():
    """加载 tokenizer"""
    if not QWEN3_5_PATH.exists():
        pytest.skip(f"Model not found at {QWEN3_5_PATH}")

    return TokenizerWrapper(str(QWEN3_5_PATH))


@pytest.fixture(scope="module")
def generator(qwen3_5_model):
    """创建 Generator"""
    return Generator(qwen3_5_model, device="cuda")


@pytest.fixture(scope="module")
def test_cases():
    """加载测试用例"""
    if not TEST_CASES_FILE.exists():
        # 如果文件不存在，返回默认测试用例
        return [
            {
                "name": "简单问候",
                "prompt": "你好",
                "max_tokens": 20,
                "temperature": 0.0,
                "description": "测试基本的问候语生成",
            },
            {
                "name": "数学问题",
                "prompt": "1加1等于",
                "max_tokens": 10,
                "temperature": 0.0,
                "description": "测试简单的数学推理",
            },
        ]

    with TEST_CASES_FILE.open(encoding="utf-8") as f:
        data = json.load(f)
    return data["test_cases"]


# ============================================================================
# 基础规则检查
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


def check_token_diversity(token_ids: list[int], min_unique_ratio: float = 0.25) -> tuple[bool, str]:
    """
    检查生成的token是否有足够的多样性

    Args:
        token_ids: token ID列表
        min_unique_ratio: 最小的唯一token比例（对Qwen3.5放宽到0.25）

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
# 语义测试
# ============================================================================


@pytest.mark.slow
@pytest.mark.semantic
def test_qwen3_5_semantic_quality_golden_samples(generator, tokenizer, test_cases):
    """
    Qwen3.5语义质量测试：使用黄金样本验证生成文本是否有意义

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

        try:
            sequence = generator.generate(request)
            generated_text = tokenizer.decode(sequence.generated_token_ids)
            full_text = tokenizer.decode(sequence.all_token_ids.tolist())

            print(f"生成的文本: {generated_text}")
            print(f"完整文本: {full_text}")

            # 检查预期内容（只要包含其中一个即可）
            if expected_contains:
                found = any(expected in full_text for expected in expected_contains)

                if not found:
                    error_msg = f"预期包含以下任意一个: {expected_contains}，但都未找到"
                    failed_cases.append(
                        {"name": name, "errors": [error_msg], "generated": full_text}
                    )
                    print(f"❌ 失败: {error_msg}")
                else:
                    matched = [exp for exp in expected_contains if exp in full_text]
                    print(f"✅ 通过（匹配到: {matched}）")
            else:
                # 没有预期内容时，只要生成了非空文本就通过
                if generated_text.strip():
                    print("✅ 通过（生成了非空文本）")
                else:
                    error_msg = "生成的文本为空"
                    failed_cases.append(
                        {"name": name, "errors": [error_msg], "generated": full_text}
                    )
                    print(f"❌ 失败: {error_msg}")

        except Exception as e:
            error_msg = f"生成失败: {e}"
            failed_cases.append({"name": name, "errors": [error_msg], "generated": ""})
            print(f"❌ 失败: {error_msg}")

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
def test_qwen3_5_basic_quality_checks(generator, tokenizer):
    """
    Qwen3.5基础质量检查：检测明显的生成问题（重复、乱码等）

    这个测试不依赖预定义的答案，而是检查基本的质量指标
    """
    test_prompts = [
        "今天天气很好，",
        "人工智能是",
        "Python编程语言",
        "1加1等于",
    ]

    failed_prompts = []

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

        try:
            sequence = generator.generate(request)
            generated_text = tokenizer.decode(sequence.generated_token_ids)

            print(f"生成的文本: {generated_text}")

            # 执行各项检查
            checks = [
                ("内容检查", check_has_meaningful_content(generated_text)),
                ("重复检查", check_no_excessive_repetition(generated_text)),
                ("多样性检查", check_token_diversity(sequence.generated_token_ids)),
            ]

            errors = []
            for check_name, (passed, error_msg) in checks:
                if not passed:
                    errors.append(error_msg)
                    print(f"❌ {check_name}: {error_msg}")
                else:
                    print(f"✅ {check_name}: 通过")

            if errors:
                failed_prompts.append((prompt, errors, generated_text))

        except Exception as e:
            error_msg = f"生成失败: {e}"
            failed_prompts.append((prompt, [error_msg], ""))
            print(f"❌ {error_msg}")

    if failed_prompts:
        error_messages = []
        for prompt, errors, generated_text in failed_prompts:
            error_messages.append(f"Prompt '{prompt}':")
            for error in errors:
                error_messages.append(f"  - {error}")
            error_messages.append(f"  生成: {generated_text}")

        pytest.fail(
            f"{len(failed_prompts)}/{len(test_prompts)} 个提示词未通过质量检查:\n"
            + "\n".join(error_messages)
        )


@pytest.mark.slow
@pytest.mark.semantic
def test_qwen3_5_greedy_generation_stability(generator, tokenizer):
    """
    测试Qwen3.5在贪婪解码下的稳定性

    多次运行相同的提示词，应该生成相同的输出
    """
    prompt = "你好，我是"
    num_runs = 3
    max_tokens = 10

    print(f"\n{'=' * 60}")
    print(f"稳定性测试: '{prompt}'")
    print(f"运行次数: {num_runs}, max_tokens: {max_tokens}")

    outputs = []

    for run in range(num_runs):
        prompt_ids = torch.tensor(tokenizer.encode(prompt))
        request = GenerationRequest(
            prompt=prompt,
            prompt_token_ids=prompt_ids,
            max_tokens=max_tokens,
            temperature=0.0,  # 贪婪解码
        )

        sequence = generator.generate(request)
        generated_text = tokenizer.decode(sequence.generated_token_ids)
        outputs.append(generated_text)

        print(f"运行 {run + 1}: {generated_text}")

    # 检查所有输出是否相同
    if len(set(outputs)) == 1:
        print("✅ 所有运行生成了相同的输出（贪婪解码稳定）")
    else:
        unique_outputs = list(set(outputs))
        pytest.fail(
            f"贪婪解码不稳定！生成了 {len(unique_outputs)} 种不同的输出:\n"
            + "\n".join(f"  - {out}" for out in unique_outputs)
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s", "-m", "semantic"])
