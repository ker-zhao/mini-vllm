"""
Qwen3.5 输出对比测试

验证 miniLLM 实现与 HuggingFace 官方实现的输出是否一致
"""

from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from minillm import load_model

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
    """加载 tokenizer（在线）"""
    try:
        return AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    except Exception as e:
        pytest.skip(f"Failed to load tokenizer: {e}")


@pytest.fixture(scope="module")
def hf_model(model_path):
    """加载 HuggingFace 官方模型"""
    try:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_path),
            dtype=torch.float32,
            trust_remote_code=True,
        )
        model.eval()
        model.to("cpu")
        return model
    except Exception as e:
        pytest.skip(f"Failed to load HuggingFace model: {e}")


@pytest.fixture(scope="module")
def mini_model(model_path):
    """加载 miniLLM 模型（使用统一接口）"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return load_model(str(model_path), device=device)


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
    assert (
        hf_logits.shape == mini_logits.shape
    ), f"Shape mismatch: HF={hf_logits.shape}, Mini={mini_logits.shape}"

    # 计算差异
    diff = torch.abs(hf_logits - mini_logits)
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()

    print(f"\n测试文本: {text}")
    print(f"形状: {hf_logits.shape}")
    print(f"最大差异: {max_diff:.6e}")
    print(f"平均差异: {mean_diff:.6e}")

    # 验证差异在可接受范围内
    assert max_diff < 1e-3, f"Max difference too large: {max_diff:.6e}"
    assert mean_diff < 1e-4, f"Mean difference too large: {mean_diff:.6e}"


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

    assert max_diff < 1e-3, f"Max diff too large: {max_diff:.6e}"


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

    # 多级精度检查
    assert max_diff < 1e-3, "Failed 1e-3 precision"
    assert mean_diff < 1e-4, "Failed 1e-4 average precision"

    if max_diff < 1e-4:
        print("  ✅ 达到 1e-4 精度（优秀）")
    elif max_diff < 1e-3:
        print("  ✅ 达到 1e-3 精度（良好）")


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

        # miniLLM（暂时不支持 attention_mask，使用单个处理）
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

        print(f"\n文本 {i+1}: {texts[i]}")
        print(f"  有效长度: {seq_len}")
        print(f"  最大差异: {max_diff:.6e}")

        assert max_diff < 1e-3, f"Batch item {i} diff too large: {max_diff:.6e}"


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

    assert max_diff < 1e-3, f"Long sequence max diff too large: {max_diff:.6e}"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s", "-m", "comparison"])
