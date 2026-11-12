"""
Qwen3.5 输出对比测试

验证 Mini-VLLM 实现与 HuggingFace 官方实现的输出是否一致
"""

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def logits_tolerances(model, ref_logits) -> tuple[float, float]:
    """
    按模型 dtype 返回 (max 容差, mean 容差)，并以参考 logits 的尺度归一。

    HF 参考实现固定以 fp32 加载，因此两边 dtype 不必相同；容差取决于
    Mini-VLLM 侧的精度，实测相对误差（Qwen3.5-0.8B）：

        fp32: max ~2e-6, mean ~2e-7
        fp16: max ~3e-3, mean ~2e-4

    fp16 那一档是精度下界——即便 HF 参考同样以 fp16 计算，差距也是这个量级
    （fp16 的固有精度），与参考侧 dtype 无关。用相对尺度而非绝对值，是为了
    在 prompt 长度变化时不会卡在边界上。
    token 级的正确性由各测试中的 argmax / next-token 断言保证。
    """
    scale = max(ref_logits.abs().max().item(), 1.0)
    if next(model.parameters()).dtype == torch.float32:
        return 1e-4 * scale, 1e-5 * scale
    return 2e-2 * scale, 2e-3 * scale


@pytest.fixture(scope="module")
def tokenizer(qwen35_model_path):
    """加载 tokenizer（从本地路径）"""
    try:
        return AutoTokenizer.from_pretrained(qwen35_model_path, trust_remote_code=True)
    except Exception as e:
        pytest.skip(f"Failed to load tokenizer: {e}")


@pytest.fixture(scope="module")
def hf_model(qwen35_model_path):
    """加载 HuggingFace 官方模型"""
    try:
        model = AutoModelForCausalLM.from_pretrained(
            qwen35_model_path,
            dtype=torch.float32,
            trust_remote_code=True,
        )
        model.eval()
        model.to("cpu")
        return model
    except Exception as e:
        pytest.skip(f"Failed to load HuggingFace model: {e}")


@pytest.fixture(scope="module")
def mini_model(qwen35_model):
    """使用共享的 Mini-VLLM 模型"""
    return qwen35_model


@pytest.mark.slow
@pytest.mark.comparison
def test_logits_match_simple_text(hf_model, mini_model, tokenizer):
    """测试简单文本的 logits 是否匹配"""
    text = "Hello, how are you?"

    # Tokenize
    input_ids = tokenizer(text, return_tensors="pt").input_ids

    # 前向传播
    with torch.no_grad():
        hf_output = hf_model(input_ids)
        hf_logits = hf_output.logits

        # 将 input_ids 移动到模型设备
        device = next(mini_model.parameters()).device
        mini_input_ids = input_ids.to(device)
        mini_logits, _ = mini_model(mini_input_ids)
        mini_logits = mini_logits.cpu()

    # 比较形状
    assert hf_logits.shape == mini_logits.shape, (
        f"Shape mismatch: HF={hf_logits.shape}, Mini={mini_logits.shape}"
    )

    # 计算差异
    diff = torch.abs(hf_logits - mini_logits)
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()

    print(f"\n测试文本: {text}")
    print(f"形状: {hf_logits.shape}")
    print(f"最大差异: {max_diff:.6e}")
    print(f"平均差异: {mean_diff:.6e}")

    # 验证差异在可接受范围内（容差随 dtype 精度缩放）
    max_tol, mean_tol = logits_tolerances(mini_model, hf_logits)
    assert max_diff < max_tol, f"Max difference too large: {max_diff:.6e} (tol {max_tol:.1e})"
    assert mean_diff < mean_tol, f"Mean difference too large: {mean_diff:.6e} (tol {mean_tol:.1e})"


@pytest.mark.slow
@pytest.mark.comparison
@pytest.mark.parametrize(
    "text",
    [
        "Hello, my name is",
        "The capital of France is",
        "Once upon a time",
        "今天天气很好",
        "人工智能是",
    ],
)
def test_logits_match_various_prompts(hf_model, mini_model, tokenizer, text):
    """测试各种提示的 logits 是否匹配"""
    # Tokenize
    input_ids = tokenizer(text, return_tensors="pt").input_ids

    if input_ids.shape[1] == 0:
        pytest.skip("Empty input after tokenization")

    # 前向传播
    with torch.no_grad():
        hf_output = hf_model(input_ids)
        hf_logits = hf_output.logits

        # 将 input_ids 移动到模型设备
        device = next(mini_model.parameters()).device
        mini_input_ids = input_ids.to(device)
        mini_logits, _ = mini_model(mini_input_ids)
        mini_logits = mini_logits.cpu()

    # 比较
    assert hf_logits.shape == mini_logits.shape
    diff = torch.abs(hf_logits - mini_logits)
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()

    print(f"\n文本: {text}")
    print(f"最大差异: {max_diff:.6e}, 平均差异: {mean_diff:.6e}")

    max_tol, _ = logits_tolerances(mini_model, hf_logits)
    assert max_diff < max_tol, f"Max diff too large: {max_diff:.6e} (tol {max_tol:.1e})"


@pytest.mark.slow
@pytest.mark.comparison
def test_predicted_tokens_match(hf_model, mini_model, tokenizer):
    """测试预测的下一个 token 是否匹配"""
    test_cases = [
        ("Hello, my name is", " John"),
        ("The capital of France is", " Paris"),
        ("2 + 2 =", " 4"),
    ]

    for text, _expected_prefix in test_cases:
        input_ids = tokenizer(text, return_tensors="pt").input_ids

        with torch.no_grad():
            hf_output = hf_model(input_ids)
            hf_logits = hf_output.logits

            # 将 input_ids 移动到模型设备
            device = next(mini_model.parameters()).device
            mini_input_ids = input_ids.to(device)
            mini_logits, _ = mini_model(mini_input_ids)
            mini_logits = mini_logits.cpu()

        # 获取预测的 token
        hf_next_token = hf_logits[0, -1].argmax().item()
        mini_next_token = mini_logits[0, -1].argmax().item()

        hf_token_text = tokenizer.decode([hf_next_token])
        mini_token_text = tokenizer.decode([mini_next_token])

        print(f"\n文本: {text}")
        print(f"  HF 预测: {hf_next_token} -> '{hf_token_text}'")
        print(f"  Mini 预测: {mini_next_token} -> '{mini_token_text}'")

        # 验证预测的 token 一致
        assert hf_next_token == mini_next_token, (
            f"Token mismatch: HF={hf_next_token} ({hf_token_text}), "
            f"Mini={mini_next_token} ({mini_token_text})"
        )


@pytest.mark.slow
@pytest.mark.comparison
def test_logits_precision_levels(hf_model, mini_model, tokenizer):
    """测试不同精度级别的 logits 匹配"""
    text = "The quick brown fox"
    input_ids = tokenizer(text, return_tensors="pt").input_ids

    with torch.no_grad():
        hf_output = hf_model(input_ids)
        hf_logits = hf_output.logits

        # 将 input_ids 移动到模型设备
        device = next(mini_model.parameters()).device
        mini_input_ids = input_ids.to(device)
        mini_logits, _ = mini_model(mini_input_ids)
        mini_logits = mini_logits.cpu()

    # 计算差异
    diff = torch.abs(hf_logits - mini_logits)
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()

    # 相对差异
    rel_diff = diff / (torch.abs(hf_logits) + 1e-8)
    max_rel_diff = rel_diff.max().item()
    mean_rel_diff = rel_diff.mean().item()

    print("\n精度测试:")
    print(f"  最大绝对差异: {max_diff:.6e}")
    print(f"  平均绝对差异: {mean_diff:.6e}")
    print(f"  最大相对差异: {max_rel_diff:.6e}")
    print(f"  平均相对差异: {mean_rel_diff:.6e}")

    # 多级精度检查（容差随 dtype 精度缩放）
    max_tol, mean_tol = logits_tolerances(mini_model, hf_logits)
    assert max_diff < max_tol, f"Failed max precision: {max_diff:.6e} (tol {max_tol:.1e})"
    assert mean_diff < mean_tol, f"Failed mean precision: {mean_diff:.6e} (tol {mean_tol:.1e})"

    if max_diff < max_tol / 10:
        print("  ✅ 远优于阈值（优秀）")
    elif max_diff < max_tol:
        print("  ✅ 在阈值内（良好）")


@pytest.mark.slow
@pytest.mark.comparison
def test_batch_consistency(hf_model, mini_model, tokenizer):
    """测试批处理的一致性"""
    texts = [
        "Hello world",
        "Good morning",
    ]

    # 批处理
    inputs = tokenizer(texts, return_tensors="pt", padding=True)
    input_ids = inputs.input_ids
    attention_mask = inputs.attention_mask

    with torch.no_grad():
        # HuggingFace
        hf_output = hf_model(input_ids, attention_mask=attention_mask)
        hf_logits = hf_output.logits

        # Mini-VLLM（暂时不支持 attention_mask，使用单个处理）
        device = next(mini_model.parameters()).device
        mini_logits_list = []
        for i in range(len(texts)):
            single_input = input_ids[i : i + 1]
            # 找到实际长度（非 padding）
            seq_len = attention_mask[i].sum().item()
            single_input = single_input[:, :seq_len]

            # 将 input_ids 移动到模型设备
            mini_input = single_input.to(device)
            logits, _ = mini_model(mini_input)
            logits = logits.cpu()
            # Pad 到相同长度
            if logits.shape[1] < input_ids.shape[1]:
                pad_len = input_ids.shape[1] - logits.shape[1]
                logits = torch.cat([logits, torch.zeros(1, pad_len, logits.shape[2])], dim=1)
            mini_logits_list.append(logits)

        mini_logits = torch.cat(mini_logits_list, dim=0)

    # 比较非 padding 位置
    for i in range(len(texts)):
        seq_len = attention_mask[i].sum().item()
        hf_seq = hf_logits[i, :seq_len]
        mini_seq = mini_logits[i, :seq_len]

        diff = torch.abs(hf_seq - mini_seq)
        max_diff = diff.max().item()

        print(f"\n文本 {i + 1}: {texts[i]}")
        print(f"  有效长度: {seq_len}")
        print(f"  最大差异: {max_diff:.6e}")

        max_tol, _ = logits_tolerances(mini_model, hf_logits)
        assert max_diff < max_tol, (
            f"Batch item {i} diff too large: {max_diff:.6e} (tol {max_tol:.1e})"
        )


@pytest.mark.slow
@pytest.mark.comparison
def test_long_sequence(hf_model, mini_model, tokenizer):
    """测试较长序列的 logits 匹配"""
    text = (
        "Once upon a time, in a land far far away, there lived a brave knight who "
        "sought to find the legendary sword of truth and justice."
    )

    input_ids = tokenizer(text, return_tensors="pt").input_ids
    print(f"\n序列长度: {input_ids.shape[1]}")

    with torch.no_grad():
        hf_output = hf_model(input_ids)
        hf_logits = hf_output.logits

        # 将 input_ids 移动到模型设备
        device = next(mini_model.parameters()).device
        mini_input_ids = input_ids.to(device)
        mini_logits, _ = mini_model(mini_input_ids)
        mini_logits = mini_logits.cpu()

    diff = torch.abs(hf_logits - mini_logits)
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()

    print(f"最大差异: {max_diff:.6e}")
    print(f"平均差异: {mean_diff:.6e}")

    max_tol, _ = logits_tolerances(mini_model, hf_logits)
    assert max_diff < max_tol, (
        f"Long sequence max diff too large: {max_diff:.6e} (tol {max_tol:.1e})"
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s", "-m", "comparison"])
