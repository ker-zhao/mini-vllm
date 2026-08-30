"""
Qwen3.5 权重加载测试

验证从 HuggingFace checkpoint 加载权重的正确性
"""

from pathlib import Path

import pytest
import torch

from minillm.config.qwen3_5_config import Qwen3_5Config
from minillm.model_loader.qwen3_5_loader import load_weights_from_hf
from minillm.models.qwen3_5 import Qwen3_5ForCausalLM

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
    """创建并加载 Qwen3.5 模型"""
    config = Qwen3_5Config.from_pretrained(str(model_path))
    model = Qwen3_5ForCausalLM(config)
    model.eval()

    # 加载权重
    loaded, total, missing = load_weights_from_hf(model, str(model_path), verbose=False)

    # 记录加载信息
    model._weight_load_info = {
        "loaded": loaded,
        "total": total,
        "missing": missing,
        "load_rate": loaded / total if total > 0 else 0,
    }

    yield model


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


def test_model_creation(model_path):
    """测试模型创建"""
    config = Qwen3_5Config.from_pretrained(str(model_path))
    model = Qwen3_5ForCausalLM(config)

    # 检查模型结构
    assert hasattr(model, "model"), "model should have 'model' attribute"
    assert hasattr(model, "lm_head"), "model should have 'lm_head' attribute"

    # 检查层数
    assert len(model.model.layers) == config.num_hidden_layers

    # 检查参数数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n模型参数: {total_params:,} ({total_params/1e6:.1f}M)")

    assert total_params > 0, "Model should have parameters"


def test_weight_loading(qwen35_model):
    """测试权重加载"""
    info = qwen35_model._weight_load_info

    print("\n权重加载信息:")
    print(f"  成功加载: {info['loaded']}/{info['total']} ({info['load_rate']*100:.1f}%)")
    print(f"  缺失参数: {len(info['missing'])} 个")

    # 检查加载率
    assert info["load_rate"] >= 0.95, f"Weight load rate too low: {info['load_rate']*100:.1f}%"

    # 对于 Qwen3.5，缺失 1 个参数是正常的（lm_head 使用权重共享）
    assert len(info["missing"]) <= 1, f"Too many missing weights: {len(info['missing'])}"


def test_forward_pass(qwen35_model):
    """测试前向传播"""
    batch_size = 2
    seq_len = 10

    # 创建随机输入
    input_ids = torch.randint(0, qwen35_model.config.vocab_size, (batch_size, seq_len))

    # 前向传播
    with torch.no_grad():
        logits, kv_caches = qwen35_model(input_ids)

    # 检查输出形状
    assert logits.shape == (batch_size, seq_len, qwen35_model.config.vocab_size)
    assert len(kv_caches) == qwen35_model.config.num_hidden_layers

    # 检查数值有效性
    assert not torch.isnan(logits).any(), "Logits contain NaN"
    assert not torch.isinf(logits).any(), "Logits contain Inf"

    print("\n前向传播:")
    print(f"  输入形状: {input_ids.shape}")
    print(f"  输出形状: {logits.shape}")
    print(f"  KV cache 层数: {len(kv_caches)}")
    print(f"  Logits 范围: [{logits.min().item():.2f}, {logits.max().item():.2f}]")


def test_kv_cache_functionality(qwen35_model):
    """测试 KV Cache 功能"""
    batch_size = 1
    seq_len_1 = 8
    seq_len_2 = 1

    # 第一次前向传播（prefill）
    input_ids_1 = torch.randint(0, qwen35_model.config.vocab_size, (batch_size, seq_len_1))

    with torch.no_grad():
        logits_1, kv_caches = qwen35_model(input_ids_1)

    assert len(kv_caches) == qwen35_model.config.num_hidden_layers

    # 第二次前向传播（decode，使用 cache）
    input_ids_2 = torch.randint(0, qwen35_model.config.vocab_size, (batch_size, seq_len_2))

    with torch.no_grad():
        logits_2, new_kv_caches = qwen35_model(input_ids_2, kv_caches=kv_caches)

    assert logits_2.shape == (batch_size, seq_len_2, qwen35_model.config.vocab_size)
    assert len(new_kv_caches) == qwen35_model.config.num_hidden_layers

    print("\nKV Cache 测试:")
    print(f"  Prefill: {input_ids_1.shape} -> cache 创建")
    print(f"  Decode: {input_ids_2.shape} -> cache 复用")
    print("  ✅ KV Cache 功能正常")


def test_weight_shapes_match_config(qwen35_model):
    """测试权重形状与配置匹配"""
    config = qwen35_model.config

    # 检查 embedding
    assert qwen35_model.model.embed_tokens.weight.shape[0] == config.vocab_size
    assert qwen35_model.model.embed_tokens.weight.shape[1] == config.hidden_size

    # 检查 lm_head（如果不共享权重）
    if not config.tie_word_embeddings:
        assert qwen35_model.lm_head.weight.shape[0] == config.vocab_size
        assert qwen35_model.lm_head.weight.shape[1] == config.hidden_size

    # 检查层数
    assert len(qwen35_model.model.layers) == config.num_hidden_layers

    print("\n权重形状验证:")
    print(f"  Embedding: {qwen35_model.model.embed_tokens.weight.shape}")
    print(f"  LM Head: {qwen35_model.lm_head.weight.shape}")
    print(f"  层数: {len(qwen35_model.model.layers)}")


@pytest.mark.parametrize("layer_idx", [0, 3, 7])
def test_layer_types(qwen35_model, layer_idx):
    """测试不同层的类型"""
    if layer_idx >= qwen35_model.config.num_hidden_layers:
        pytest.skip(f"Layer {layer_idx} does not exist")

    layer = qwen35_model.model.layers[layer_idx]
    expected_type = qwen35_model.config.layer_types[layer_idx]

    if expected_type == "linear_attention":
        assert hasattr(layer, "linear_attn"), f"Layer {layer_idx} should have linear_attn"
        assert not hasattr(layer, "self_attn"), f"Layer {layer_idx} should not have self_attn"
    else:
        assert hasattr(layer, "self_attn"), f"Layer {layer_idx} should have self_attn"
        assert not hasattr(layer, "linear_attn"), f"Layer {layer_idx} should not have linear_attn"

    print(f"\nLayer {layer_idx}: {expected_type} ✅")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
