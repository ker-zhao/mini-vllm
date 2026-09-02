"""
Qwen3.5 权重加载测试

验证通过统一的 load_model() 接口加载模型的正确性
"""

from pathlib import Path

import pytest
import torch

from minillm import load_model
from minillm.config.qwen3_5_config import Qwen3_5Config

# 模型路径
QWEN35_08B_PATH = (
    Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3.5-0.8B" / "snapshots"
)


def find_latest_snapshot(base_path: Path) -> Path | None:
    """查找最新的模型快照"""
    if not base_path.exists():
        return None

    snapshots = [d for d in base_path.iterdir() if d.is_dir()]
    if not snapshots:
        return None

    # 返回第一个快照（通常只有一个）
    return snapshots[0]


@pytest.fixture(scope="module")
def model_path():
    """获取本地模型路径"""
    snapshot_path = find_latest_snapshot(QWEN35_08B_PATH)
    if snapshot_path is None or not snapshot_path.exists():
        pytest.skip(f"Qwen3.5-0.8B model not found at {QWEN35_08B_PATH}")
    return snapshot_path


@pytest.fixture(scope="module")
def qwen35_model(model_path):
    """使用统一接口加载 Qwen3.5 模型"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return load_model(str(model_path), device=device)


def test_model_path_exists(model_path):
    """测试模型路径存在"""
    assert model_path.exists(), f"Model path does not exist: {model_path}"
    assert model_path.is_dir(), f"Model path is not a directory: {model_path}"


def test_config_loading(model_path):
    """测试配置加载"""
    config = Qwen3_5Config.from_pretrained(str(model_path))

    # 检查关键配置
    assert config.vocab_size > 0, "vocab_size should be positive"
    assert config.hidden_size > 0, "hidden_size should be positive"
    assert config.num_hidden_layers > 0, "num_hidden_layers should be positive"
    assert config.num_attention_heads > 0, "num_attention_heads should be positive"

    # 检查 Qwen3.5 特有的配置
    assert hasattr(config, "layer_types"), "config should have layer_types"
    assert len(config.layer_types) == config.num_hidden_layers

    print("\n配置信息:")
    print(f"  vocab_size: {config.vocab_size}")
    print(f"  hidden_size: {config.hidden_size}")
    print(f"  num_hidden_layers: {config.num_hidden_layers}")
    print(f"  layer_types: {config.layer_types[:5]}...")


def test_model_loading_via_interface(qwen35_model):
    """测试通过统一接口加载模型"""
    # 检查模型已成功加载
    assert qwen35_model is not None, "Model should be loaded"

    # 检查模型结构
    assert hasattr(qwen35_model, "model"), "model should have 'model' attribute"
    assert hasattr(qwen35_model, "lm_head"), "model should have 'lm_head' attribute"
    assert hasattr(qwen35_model, "config"), "model should have 'config' attribute"

    # 检查层数
    assert len(qwen35_model.model.layers) == qwen35_model.config.num_hidden_layers

    # 检查参数数量
    total_params = sum(p.numel() for p in qwen35_model.parameters())
    print(f"\n模型参数: {total_params:,} ({total_params/1e6:.1f}M)")

    assert total_params > 0, "Model should have parameters"

    # 模型应该处于评估模式
    assert not qwen35_model.training, "Model should be in eval mode"


def test_forward_pass(qwen35_model):
    """测试前向传播"""
    batch_size = 2
    seq_len = 10

    # 创建随机输入（在模型所在的设备上）
    device = next(qwen35_model.parameters()).device
    input_ids = torch.randint(
        0, qwen35_model.config.vocab_size, (batch_size, seq_len), device=device
    )

    # 前向传播
    with torch.no_grad():
        logits, kv_caches = qwen35_model(input_ids)

    # 检查输出形状
    assert logits.shape == (batch_size, seq_len, qwen35_model.config.vocab_size)
    print("\n前向传播:")
    print(f"  输入: {input_ids.shape}")
    print(f"  输出: {logits.shape}")

    # 检查 KV cache
    assert kv_caches is not None, "KV caches should not be None"
    assert len(kv_caches) == qwen35_model.config.num_hidden_layers
    print(f"  KV cache 层数: {len(kv_caches)}")


def test_kv_cache(qwen35_model):
    """测试 KV cache 功能"""
    batch_size = 1
    seq_len = 5

    # 获取模型设备
    device = next(qwen35_model.parameters()).device

    # 第一次前向传播（prefill）
    input_ids_1 = torch.randint(
        0, qwen35_model.config.vocab_size, (batch_size, seq_len), device=device
    )

    with torch.no_grad():
        logits_1, kv_caches = qwen35_model(input_ids_1)

    # 第二次前向传播（decode，使用 KV cache）
    input_ids_2 = torch.randint(0, qwen35_model.config.vocab_size, (batch_size, 1), device=device)

    with torch.no_grad():
        logits_2, kv_caches_2 = qwen35_model(input_ids_2, kv_caches=kv_caches)

    # 检查输出
    assert logits_2.shape == (batch_size, 1, qwen35_model.config.vocab_size)
    assert len(kv_caches_2) == qwen35_model.config.num_hidden_layers

    print("\nKV Cache 测试:")
    print(f"  Prefill: {input_ids_1.shape} -> {logits_1.shape}")
    print(f"  Decode: {input_ids_2.shape} -> {logits_2.shape}")


def test_weight_shapes(qwen35_model):
    """测试权重形状与配置匹配"""
    config = qwen35_model.config

    # Embedding
    assert qwen35_model.model.embed_tokens.weight.shape == (config.vocab_size, config.hidden_size)

    # LM Head（可能共享权重）
    if config.tie_word_embeddings:
        assert qwen35_model.lm_head.weight is qwen35_model.model.embed_tokens.weight
        print("\n权重共享: lm_head 与 embed_tokens 共享权重")
    else:
        assert qwen35_model.lm_head.weight.shape == (config.vocab_size, config.hidden_size)

    # Final norm
    assert qwen35_model.model.norm.weight.shape == (config.hidden_size,)

    print("\n权重形状验证通过")


def test_layer_types(qwen35_model):
    """测试不同类型的层"""
    config = qwen35_model.config

    linear_attn_count = 0
    full_attn_count = 0

    for idx, layer in enumerate(qwen35_model.model.layers):
        layer_type = config.layer_types[idx]

        if layer_type == "linear_attention":
            assert hasattr(layer, "linear_attn"), f"Layer {idx} should have linear_attn"
            linear_attn_count += 1
        elif layer_type == "full_attention":
            assert hasattr(layer, "self_attn"), f"Layer {idx} should have self_attn"
            full_attn_count += 1

    print("\n层类型统计:")
    print(f"  Linear Attention: {linear_attn_count}")
    print(f"  Full Attention: {full_attn_count}")

    assert linear_attn_count > 0, "Should have at least one linear attention layer"
    assert full_attn_count > 0, "Should have at least one full attention layer"


def test_generation_basic(qwen35_model):
    """测试基本生成功能"""
    # 获取模型设备
    device = next(qwen35_model.parameters()).device

    # 简单的输入
    input_ids = torch.tensor([[1, 2, 3, 4, 5]], device=device)

    # 生成少量 token
    with torch.no_grad():
        output_ids = qwen35_model.generate(input_ids, max_new_tokens=5, temperature=0.0)

    # 检查输出
    assert output_ids.shape[0] == 1, "Batch size should be 1"
    assert output_ids.shape[1] == input_ids.shape[1] + 5, "Should generate 5 new tokens"

    print("\n生成测试:")
    print(f"  输入长度: {input_ids.shape[1]}")
    print(f"  输出长度: {output_ids.shape[1]}")
    print(f"  生成的 tokens: {output_ids[0, input_ids.shape[1]:].tolist()}")


def test_batch_independence(qwen35_model):
    """测试批次间的独立性"""
    batch_size = 2
    seq_len = 10

    # 获取模型设备
    device = next(qwen35_model.parameters()).device

    # 创建两个不同的输入
    input_ids = torch.randint(
        0, qwen35_model.config.vocab_size, (batch_size, seq_len), device=device
    )

    with torch.no_grad():
        logits_batch, _ = qwen35_model(input_ids)

        # 分别处理每个样本
        logits_separate = []
        for i in range(batch_size):
            logits_i, _ = qwen35_model(input_ids[i : i + 1])
            logits_separate.append(logits_i)

    # 检查批次处理和单独处理的结果是否一致
    max_diffs = []
    for i in range(batch_size):
        max_diff = torch.abs(logits_batch[i] - logits_separate[i][0]).max().item()
        max_diffs.append(max_diff)
        assert max_diff < 1e-4, f"Batch {i} differs by {max_diff}"

    print(f"\n批次独立性测试通过 (最大差异: {max(max_diffs):.2e})")
