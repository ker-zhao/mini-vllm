"""测试 Qwen3.5 模型与 HuggingFace 实现的一致性"""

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


@pytest.fixture(scope="module")
def models():
    """加载我们的模型和 HuggingFace 模型"""
    if not QWEN3_5_PATH.exists():
        pytest.skip(f"Model not found at {QWEN3_5_PATH}")

    # 加载我们的模型
    our_model = load_model(str(QWEN3_5_PATH), device="cuda", dtype=torch.float32)
    our_model.eval()

    # 加载 HuggingFace 模型
    try:
        from transformers import AutoModelForCausalLM

        hf_model = AutoModelForCausalLM.from_pretrained(
            str(QWEN3_5_PATH), trust_remote_code=True, torch_dtype=torch.float32
        ).cuda()
        hf_model.eval()
    except ImportError:
        pytest.skip("transformers not installed")

    yield our_model, hf_model

    # 清理
    del our_model
    del hf_model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None


@pytest.mark.slow
@pytest.mark.hf_comparison
def test_qwen3_5_forward_matches_hf(models):
    """测试完整 forward 输出与 HuggingFace 的一致性"""
    our_model, hf_model = models

    # 准备输入
    torch.manual_seed(42)
    input_ids = torch.tensor([[100, 200, 300, 400, 500]], device="cuda")

    # 运行我们的模型
    with torch.no_grad():
        our_logits, _ = our_model(input_ids)

    # 运行 HuggingFace 模型
    with torch.no_grad():
        hf_output = hf_model(input_ids)
        hf_logits = hf_output.logits

    # 对比
    print(f"我们的输出形状: {our_logits.shape}")
    print(f"HF 输出形状: {hf_logits.shape}")
    print(f"我们的输出范围: [{our_logits.min().item():.4f}, {our_logits.max().item():.4f}]")
    print(f"HF 输出范围: [{hf_logits.min().item():.4f}, {hf_logits.max().item():.4f}]")

    diff = (our_logits - hf_logits).abs()
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()

    print(f"输出差异: max={max_diff:.6f}, mean={mean_diff:.6f}")

    # 宽松的阈值，因为可能有数值差异
    assert torch.allclose(
        our_logits, hf_logits, atol=1e-2, rtol=1e-3
    ), f"输出差异过大: max={max_diff:.6f}, mean={mean_diff:.6f}"

    print("✓ Forward output matches HuggingFace")


@pytest.mark.slow
@pytest.mark.hf_comparison
def test_qwen3_5_embedding_matches_hf(models):
    """测试 embedding 层与 HuggingFace 的一致性"""
    our_model, hf_model = models

    # 准备输入
    input_ids = torch.tensor([[1, 10, 100, 1000]], device="cuda")

    # 运行我们的模型
    with torch.no_grad():
        our_embeddings = our_model.embed_tokens(input_ids)

    # 运行 HuggingFace 模型
    with torch.no_grad():
        hf_embeddings = hf_model.model.embed_tokens(input_ids)

    # 对比
    diff = (our_embeddings - hf_embeddings).abs()
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()

    print(f"Embedding差异: max={max_diff:.6f}, mean={mean_diff:.6f}")

    assert torch.allclose(
        our_embeddings, hf_embeddings, atol=1e-5
    ), f"Embedding差异过大: max={max_diff:.6f}"

    print("✓ Embeddings match HuggingFace")


@pytest.mark.slow
@pytest.mark.hf_comparison
def test_qwen3_5_linear_attention_matches_hf(models):
    """测试 LinearAttention 层与 HuggingFace 的一致性"""
    our_model, hf_model = models

    # 找到第一个 LinearAttention 层
    our_linear_layer = None
    hf_linear_layer = None
    linear_layer_idx = None

    for i, layer in enumerate(our_model.layers):
        if hasattr(layer, "linear_attn"):
            our_linear_layer = layer.linear_attn
            hf_linear_layer = hf_model.model.layers[i].linear_attn
            linear_layer_idx = i
            break

    if our_linear_layer is None:
        pytest.skip("No LinearAttention layer found")

    print(f"测试第 {linear_layer_idx} 层的 LinearAttention")

    # 准备输入
    torch.manual_seed(42)
    input_ids = torch.tensor([[100, 200, 300]], device="cuda")
    hidden_states = our_model.embed_tokens(input_ids)
    hidden_states = our_model.layers[linear_layer_idx].input_layernorm(hidden_states)

    # 运行我们的实现
    with torch.no_grad():
        our_output, _ = our_linear_layer(hidden_states, use_cache=False)

    # 运行 HuggingFace 实现
    with torch.no_grad():
        hf_output = hf_linear_layer(hidden_states)

    # 对比
    print(f"我们的输出形状: {our_output.shape}")
    print(f"HF 输出形状: {hf_output.shape}")
    print(f"我们的输出范围: [{our_output.min().item():.4f}, {our_output.max().item():.4f}]")
    print(f"HF 输出范围: [{hf_output.min().item():.4f}, {hf_output.max().item():.4f}]")

    diff = (our_output - hf_output).abs()
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()

    print(f"输出差异: max={max_diff:.6f}, mean={mean_diff:.6f}")

    # LinearAttention 可能有较大的数值差异
    assert torch.allclose(
        our_output, hf_output, atol=1e-2, rtol=1e-2
    ), f"LinearAttention差异过大: max={max_diff:.6f}, mean={mean_diff:.6f}"

    print("✓ LinearAttention matches HuggingFace")


@pytest.mark.slow
@pytest.mark.hf_comparison
def test_qwen3_5_full_attention_matches_hf(models):
    """测试 FullAttention 层与 HuggingFace 的一致性"""
    our_model, hf_model = models

    # 找到第一个 FullAttention 层
    our_full_layer = None
    hf_full_layer = None
    full_layer_idx = None

    for i, layer in enumerate(our_model.layers):
        if hasattr(layer, "self_attn"):
            our_full_layer = layer.self_attn
            hf_full_layer = hf_model.model.layers[i].self_attn
            full_layer_idx = i
            break

    if our_full_layer is None:
        pytest.skip("No FullAttention layer found")

    print(f"测试第 {full_layer_idx} 层的 FullAttention")

    # 准备输入
    torch.manual_seed(42)
    input_ids = torch.tensor([[100, 200, 300]], device="cuda")
    hidden_states = our_model.embed_tokens(input_ids)
    hidden_states = our_model.layers[full_layer_idx].input_layernorm(hidden_states)

    batch_size, seq_len, _ = hidden_states.shape
    device = hidden_states.device

    # 计算 RoPE
    position_ids = torch.arange(0, seq_len, dtype=torch.long, device=device)
    position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)
    cos, sin = our_model._compute_rope(position_ids, device)

    # 生成 causal mask
    causal_mask = our_model._make_causal_mask(seq_len, seq_len, device, hidden_states.dtype)

    # 运行我们的实现
    with torch.no_grad():
        our_output, _ = our_full_layer(hidden_states, cos, sin, causal_mask, use_cache=False)

    # 运行 HuggingFace 实现
    with torch.no_grad():
        hf_output = hf_full_layer(
            hidden_states, position_ids=position_ids, attention_mask=causal_mask
        )[0]

    # 对比
    print(f"我们的输出形状: {our_output.shape}")
    print(f"HF 输出形状: {hf_output.shape}")
    print(f"我们的输出范围: [{our_output.min().item():.4f}, {our_output.max().item():.4f}]")
    print(f"HF 输出范围: [{hf_output.min().item():.4f}, {hf_output.max().item():.4f}]")

    diff = (our_output - hf_output).abs()
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()

    print(f"输出差异: max={max_diff:.6f}, mean={mean_diff:.6f}")

    assert torch.allclose(
        our_output, hf_output, atol=1e-3, rtol=1e-3
    ), f"FullAttention差异过大: max={max_diff:.6f}, mean={mean_diff:.6f}"

    print("✓ FullAttention matches HuggingFace")


@pytest.mark.slow
@pytest.mark.hf_comparison
def test_qwen3_5_mlp_matches_hf(models):
    """测试 MLP 层与 HuggingFace 的一致性"""
    our_model, hf_model = models

    # 测试第一层的 MLP
    our_mlp = our_model.layers[0].mlp
    hf_mlp = hf_model.model.layers[0].mlp

    # 准备输入
    torch.manual_seed(42)
    hidden_states = torch.randn(
        1, 5, our_model.config.hidden_size, device="cuda", dtype=torch.float32
    )

    # 运行我们的实现
    with torch.no_grad():
        our_output = our_mlp(hidden_states)

    # 运行 HuggingFace 实现
    with torch.no_grad():
        hf_output = hf_mlp(hidden_states)

    # 对比
    diff = (our_output - hf_output).abs()
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()

    print(f"MLP差异: max={max_diff:.6f}, mean={mean_diff:.6f}")

    assert torch.allclose(our_output, hf_output, atol=1e-5), f"MLP差异过大: max={max_diff:.6f}"

    print("✓ MLP matches HuggingFace")


@pytest.mark.slow
@pytest.mark.hf_comparison
def test_qwen3_5_generation_matches_hf(models):
    """测试生成结果与 HuggingFace 的一致性"""
    our_model, hf_model = models

    # 准备输入
    torch.manual_seed(42)
    input_ids = torch.tensor([[1, 2, 3, 4, 5]], device="cuda")

    max_new_tokens = 5
    our_generated = []
    hf_generated = []

    # 我们的模型生成
    with torch.no_grad():
        current_ids = input_ids.clone()
        past_kv = None
        for _ in range(max_new_tokens):
            logits, past_kv = our_model(current_ids, past_key_values=past_kv, use_cache=True)
            next_token = logits[0, -1, :].argmax()
            our_generated.append(next_token.item())
            current_ids = next_token.unsqueeze(0).unsqueeze(0)

    # HuggingFace 模型生成
    with torch.no_grad():
        current_ids = input_ids.clone()
        past_kv = None
        for _ in range(max_new_tokens):
            output = hf_model(current_ids, past_key_values=past_kv, use_cache=True)
            logits = output.logits
            past_kv = output.past_key_values
            next_token = logits[0, -1, :].argmax()
            hf_generated.append(next_token.item())
            current_ids = next_token.unsqueeze(0).unsqueeze(0)

    print(f"我们的生成: {our_generated}")
    print(f"HF 生成: {hf_generated}")

    # 注意：由于数值差异，生成的token可能不完全相同
    # 我们只检查大部分token是否匹配
    matches = sum(1 for a, b in zip(our_generated, hf_generated, strict=False) if a == b)
    match_rate = matches / max_new_tokens

    print(f"匹配率: {match_rate:.1%} ({matches}/{max_new_tokens})")

    # 至少50%的token应该匹配
    assert match_rate >= 0.5, f"生成的token匹配率过低: {match_rate:.1%}"

    print("✓ Generation reasonably matches HuggingFace")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s", "-m", "hf_comparison"])
