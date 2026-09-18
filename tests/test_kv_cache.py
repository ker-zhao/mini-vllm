"""
KV Cache 测试

测试传统模式和 Paged Attention 模式的 KV Cache：
1. test_kv_cache_content: 详细调试 KV cache 的实际内容
2. test_compare_kv_generation: 对比两种模式生成的 K/V 值

合并自：
- test_kv_cache_debug.py
- test_kv_compare.py
"""

import json
import os
from pathlib import Path

import pytest
import torch

from minillm.attention.block_manager import BlockManager
from minillm.config.qwen3_5_config import Qwen3_5Config
from minillm.models.qwen3_5 import Qwen3_5ForCausalLM
from minillm.models.qwen3_5.loader import load_weights_from_hf

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available",
)


# ============================================================================
# 共享工具函数
# ============================================================================


def find_qwen_model():
    """查找可用的 Qwen3.5 模型路径"""
    paths = [
        os.environ.get("QWEN_MODEL_PATH", ""),
        str(
            Path.home()
            / ".cache"
            / "huggingface"
            / "hub"
            / "models--Qwen--Qwen3.5-0.8B"
            / "snapshots"
        ),
    ]

    for model_path in paths:
        if not model_path:
            continue
        base_path = Path(model_path)
        if not base_path.exists():
            continue

        if base_path.name == "snapshots":
            subdirs = [d for d in base_path.iterdir() if d.is_dir()]
            if subdirs:
                candidate = subdirs[0]
                if (candidate / "config.json").exists():
                    return candidate

        if (base_path / "config.json").exists():
            return base_path

    return None


def load_qwen_model(model_path, device, dtype):
    """加载 Qwen3.5 模型"""
    config_path = model_path / "config.json"
    with config_path.open() as f:
        hf_config = json.load(f)

    if "text_config" in hf_config:
        hf_config = hf_config["text_config"]

    num_layers = hf_config["num_hidden_layers"]
    layer_types = ["full_attention"] * num_layers

    config = Qwen3_5Config(
        vocab_size=hf_config["vocab_size"],
        hidden_size=hf_config["hidden_size"],
        intermediate_size=hf_config["intermediate_size"],
        num_hidden_layers=num_layers,
        num_attention_heads=hf_config["num_attention_heads"],
        num_key_value_heads=hf_config["num_key_value_heads"],
        max_position_embeddings=hf_config.get("max_position_embeddings", 32768),
        rms_norm_eps=hf_config.get("rms_norm_eps", 1e-6),
        rope_theta=hf_config.get("rope_theta", 10000.0),
        attention_dropout=hf_config.get("attention_dropout", 0.0),
        layer_types=layer_types,
        partial_rotary_factor=hf_config.get("partial_rotary_factor", 1.0),
    )

    model = Qwen3_5ForCausalLM(config).to(device).to(dtype)
    model.eval()
    load_weights_from_hf(model, model_path, verbose=False)

    return model, config


class LayerCacheIndexer:
    """KV Cache 索引器，避免 torch.stack 创建副本"""

    def __init__(self, block_manager, num_layers, cache_type):
        self.block_manager = block_manager
        self.num_layers = num_layers
        self.cache_type = cache_type  # 'key' or 'value'

    def __getitem__(self, layer_idx):
        if self.cache_type == "key":
            cache, _ = self.block_manager.get_physical_kv_cache(layer_idx)
        else:  # 'value'
            _, cache = self.block_manager.get_physical_kv_cache(layer_idx)
        return cache


# ============================================================================
# 测试：KV Cache 内容调试
# ============================================================================


def test_kv_cache_content():
    """详细检查 KV cache 的实际内容（Prefill + Decode）"""

    model_path = find_qwen_model()
    if model_path is None:
        pytest.skip("Qwen model not found")

    device = torch.device("cuda")
    dtype = torch.float16

    print(f"\n加载模型: {model_path}")
    model, config = load_qwen_model(model_path, device, dtype)
    print(f"模型配置: layers={config.num_hidden_layers}, hidden={config.hidden_size}")

    # === 简单场景：3 tokens prefill ===
    prefill_len = 3
    torch.manual_seed(200)
    input_ids_prefill = torch.randint(
        0, min(1000, config.vocab_size), (1, prefill_len), device=device
    )

    print(f"\n=== 测试场景: {prefill_len} tokens prefill ===")
    print(f"输入 tokens: {input_ids_prefill[0].tolist()}")

    # === 传统模式 - Prefill ===
    print("\n--- 传统模式 Prefill ---")
    with torch.no_grad():
        logits_trad, kv_caches_trad = model(
            input_ids=input_ids_prefill,
            use_cache=True,
        )

    next_token_trad = logits_trad[0, -1, :].argmax()
    print(f"生成 token: {next_token_trad.item()}")

    # 检查传统模式的 KV cache（第一层）
    k_trad, v_trad = kv_caches_trad[0]
    print(f"传统 KV cache 形状: K={k_trad.shape}, V={v_trad.shape}")
    print("传统 K[0,0,:,:5] (所有位置的前5个维度):")
    for pos in range(prefill_len):
        print(f"  位置 {pos}: {k_trad[0, 0, pos, :5]}")

    # === Paged Attention 模式 - Prefill ===
    print("\n--- Paged Attention 模式 Prefill ---")

    block_size = 16
    max_total_len = prefill_len + 10
    blocks_per_seq = (max_total_len + block_size - 1) // block_size
    num_blocks = blocks_per_seq * 2 + 10

    block_manager = BlockManager(
        block_size=block_size,
        num_blocks=num_blocks,
        num_layers=config.num_hidden_layers,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        dtype=dtype,
        device=str(device),
        shuffle_blocks=False,
    )

    # Prefill
    blocks_needed = (prefill_len + block_size - 1) // block_size
    block_ids = block_manager.allocate(blocks_needed)
    max_blocks = (max_total_len + block_size - 1) // block_size + 5
    block_tables = torch.tensor(
        [block_ids + [0] * (max_blocks - len(block_ids))],
        dtype=torch.int32,
        device=device,
    )

    print(f"分配的 blocks: {block_ids}")
    print(f"block_size: {block_size}")

    context_lens_prefill = torch.tensor([0], dtype=torch.int32, device=device)
    cu_seqlens_prefill = torch.tensor([0, prefill_len], dtype=torch.int32, device=device)
    position_ids_prefill = torch.arange(prefill_len, device=device).unsqueeze(0)

    # 创建索引器
    key_indexer = LayerCacheIndexer(block_manager, config.num_hidden_layers, "key")
    value_indexer = LayerCacheIndexer(block_manager, config.num_hidden_layers, "value")

    # 为每一层创建 kv_caches
    kv_caches_paged = [(key_indexer, value_indexer) for _ in range(config.num_hidden_layers)]

    # 获取第一层用于调试
    key_cache_layer0 = key_indexer[0]
    print(f"Paged KV cache 形状 (layer 0): K={key_cache_layer0.shape}")

    with torch.no_grad():
        logits_paged, _ = model(
            input_ids=input_ids_prefill.view(-1),
            position_ids=position_ids_prefill,
            past_key_values=kv_caches_paged,
            block_tables=block_tables,
            context_lens=context_lens_prefill,
            cu_seqlens=cu_seqlens_prefill,
            use_cache=False,
        )

    next_token_paged = logits_paged[-1, :].argmax()
    print(f"生成 token: {next_token_paged.item()}")

    # 检查 Paged 模式的 KV cache（第一层，第一个 block）
    layer0_key = key_cache_layer0  # [num_blocks, block_size, num_kv_heads, head_dim]
    block_id = block_ids[0]
    print(f"\nPaged K[layer=0, block={block_id}, slot=0:{prefill_len}, head=0, :5] (前5个维度):")
    for slot in range(prefill_len):
        print(f"  Slot {slot}: {layer0_key[block_id, slot, 0, :5]}")

    # === 对比 Prefill ===
    print("\n=== 对比 Prefill KV Cache ===")
    print(
        f"Token 匹配: {next_token_trad.item()} == {next_token_paged.item()} ? {next_token_trad.item() == next_token_paged.item()}"
    )

    # 对比每个位置的 K
    for pos in range(prefill_len):
        k_trad_pos = k_trad[0, 0, pos, :5]
        k_paged_pos = layer0_key[block_id, pos, 0, :5]
        diff = (k_trad_pos - k_paged_pos).abs().max().item()
        print(f"位置 {pos} K 差异: {diff:.6f}")

    # === Decode 阶段 ===
    print("\n" + "=" * 60)
    print("=== Decode 阶段 ===")
    print("=" * 60)

    # === 传统模式 - Decode ===
    print("\n--- 传统模式 Decode ---")
    with torch.no_grad():
        logits_trad_decode, kv_caches_trad_decode = model(
            input_ids=next_token_trad.unsqueeze(0).unsqueeze(0),
            past_key_values=kv_caches_trad,
            use_cache=True,
        )

    next_token_trad_2 = logits_trad_decode[0, -1, :].argmax()
    print(f"生成 token: {next_token_trad_2.item()}")

    # 检查 decode 后的 KV cache
    k_trad_decode, v_trad_decode = kv_caches_trad_decode[0]
    print(f"传统 KV cache 形状: K={k_trad_decode.shape}")
    print("传统 K[0,0,:,:5] (所有位置的前5个维度):")
    for pos in range(prefill_len + 1):
        print(f"  位置 {pos}: {k_trad_decode[0, 0, pos, :5]}")

    # === Paged Attention 模式 - Decode ===
    print("\n--- Paged Attention 模式 Decode ---")

    # 检查是否需要分配新块
    total_len = prefill_len + 1
    blocks_needed_new = (total_len + block_size - 1) // block_size
    if blocks_needed_new > len(block_ids):
        new_blocks = block_manager.allocate(blocks_needed_new - len(block_ids))
        block_ids.extend(new_blocks)
        block_tables = torch.tensor(
            [block_ids + [0] * (max_blocks - len(block_ids))],
            dtype=torch.int32,
            device=device,
        )
        print(f"分配新 block: {new_blocks}")
    else:
        print(f"使用现有 blocks: {block_ids}")

    context_lens_decode = torch.tensor([prefill_len], dtype=torch.int32, device=device)
    cu_seqlens_decode = torch.tensor([0, 1], dtype=torch.int32, device=device)
    position_ids_decode = torch.tensor([[prefill_len]], dtype=torch.long, device=device)

    print(f"context_lens_decode: {context_lens_decode.tolist()}")
    print(f"cu_seqlens_decode: {cu_seqlens_decode.tolist()}")
    print(f"position_ids_decode: {position_ids_decode.tolist()}")

    # 重新获取 KV cache（物理内存是持久的）
    key_cache_layer0_before = key_indexer[0]

    print("\nDecode 前的 Paged K (应该包含 prefill 数据):")
    for slot in range(prefill_len):
        print(f"  Slot {slot}: {key_cache_layer0_before[block_ids[0], slot, 0, :5]}")

    # 重新创建 kv_caches 用于 decode
    kv_caches_paged_decode = [(key_indexer, value_indexer) for _ in range(config.num_hidden_layers)]

    with torch.no_grad():
        logits_paged_decode, _ = model(
            input_ids=next_token_paged.unsqueeze(0),
            position_ids=position_ids_decode,
            past_key_values=kv_caches_paged_decode,
            block_tables=block_tables,
            context_lens=context_lens_decode,
            cu_seqlens=cu_seqlens_decode,
            use_cache=False,
        )

    next_token_paged_2 = logits_paged_decode[-1, :].argmax()
    print(f"生成 token: {next_token_paged_2.item()}")

    # 检查 decode 后的 KV cache
    key_cache_layer0_after = key_indexer[0]
    print("\nDecode 后的 Paged K:")
    for slot in range(prefill_len + 1):
        print(f"  Slot {slot}: {key_cache_layer0_after[block_ids[0], slot, 0, :5]}")

    # === 对比 Decode ===
    print("\n=== 对比 Decode 结果 ===")
    print(
        f"Token 匹配: {next_token_trad_2.item()} == {next_token_paged_2.item()} ? {next_token_trad_2.item() == next_token_paged_2.item()}"
    )

    # 对比 logits
    max_diff = (logits_trad_decode - logits_paged_decode).abs().max().item()
    mean_diff = (logits_trad_decode - logits_paged_decode).abs().mean().item()
    print(f"Logits 差异: max={max_diff:.6f}, mean={mean_diff:.6f}")

    # 对比 KV cache
    print("\n对比 Decode 后的 KV Cache:")
    for pos in range(prefill_len + 1):
        k_trad_pos = k_trad_decode[0, 0, pos, :5]
        k_paged_pos = key_cache_layer0_after[block_ids[0], pos, 0, :5]
        diff = (k_trad_pos - k_paged_pos).abs().max().item()
        print(f"位置 {pos} K 差异: {diff:.6f}")


# ============================================================================
# 测试：对比 KV 生成
# ============================================================================


def test_compare_kv_generation():
    """对比两种模式生成的 K/V 值（简化版本）"""

    model_path = find_qwen_model()
    if model_path is None:
        pytest.skip("Qwen model not found")

    device = torch.device("cuda")
    dtype = torch.float16

    print(f"\n加载模型: {model_path}")
    model, config = load_qwen_model(model_path, device, dtype)

    # 简单场景
    prefill_len = 3
    torch.manual_seed(300)
    input_ids_prefill = torch.randint(
        0, min(1000, config.vocab_size), (1, prefill_len), device=device
    )

    print("\n=== Prefill 阶段 ===")
    print(f"输入 tokens: {input_ids_prefill[0].tolist()}")

    # === 传统模式 Prefill ===
    with torch.no_grad():
        logits_trad, kv_caches_trad = model(input_ids=input_ids_prefill, use_cache=True)
    next_token_trad = logits_trad[0, -1, :].argmax()
    k_trad_prefill, v_trad_prefill = kv_caches_trad[0]
    print(f"传统模式: next_token={next_token_trad.item()}")
    print(f"  K shape: {k_trad_prefill.shape}")

    # === Paged 模式 Prefill ===
    block_size = 16
    blocks_per_seq = 2
    num_blocks = blocks_per_seq * 2 + 10

    block_manager = BlockManager(
        block_size=block_size,
        num_blocks=num_blocks,
        num_layers=config.num_hidden_layers,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        dtype=dtype,
        device=str(device),
        shuffle_blocks=False,
    )

    blocks_needed = (prefill_len + block_size - 1) // block_size
    block_ids = block_manager.allocate(blocks_needed)
    max_blocks = 10
    block_tables = torch.tensor(
        [block_ids + [0] * (max_blocks - len(block_ids))], dtype=torch.int32, device=device
    )

    context_lens_prefill = torch.tensor([0], dtype=torch.int32, device=device)
    cu_seqlens_prefill = torch.tensor([0, prefill_len], dtype=torch.int32, device=device)
    position_ids_prefill = torch.arange(prefill_len, device=device).unsqueeze(0)

    key_indexer = LayerCacheIndexer(block_manager, config.num_hidden_layers, "key")
    value_indexer = LayerCacheIndexer(block_manager, config.num_hidden_layers, "value")

    kv_caches_paged = [(key_indexer, value_indexer) for _ in range(config.num_hidden_layers)]

    with torch.no_grad():
        logits_paged, _ = model(
            input_ids=input_ids_prefill.view(-1),
            position_ids=position_ids_prefill,
            past_key_values=kv_caches_paged,
            block_tables=block_tables,
            context_lens=context_lens_prefill,
            cu_seqlens=cu_seqlens_prefill,
            use_cache=False,
        )

    next_token_paged = logits_paged[-1, :].argmax()
    print(f"Paged 模式: next_token={next_token_paged.item()}")

    # 对比 KV cache
    k_paged_prefill = key_indexer[0]
    print(f"  K shape: {k_paged_prefill.shape}")
    print(f"\nPrefill token 匹配: {next_token_trad.item() == next_token_paged.item()}")

    # === Decode 阶段 ===
    print("\n=== Decode 阶段 ===")

    # 传统模式
    with torch.no_grad():
        logits_trad_decode, kv_caches_trad_decode = model(
            input_ids=next_token_trad.unsqueeze(0).unsqueeze(0),
            past_key_values=kv_caches_trad,
            use_cache=True,
        )
    next_token_trad_2 = logits_trad_decode[0, -1, :].argmax()
    k_trad_decode, v_trad_decode = kv_caches_trad_decode[0]

    print(f"传统模式: next_token={next_token_trad_2.item()}")
    print(f"  Decode 后 K shape: {k_trad_decode.shape}")
    print(f"  位置 3 的 K[:5]: {k_trad_decode[0, 0, 3, :5]}")

    # Paged 模式
    total_len = prefill_len + 1
    blocks_needed_new = (total_len + block_size - 1) // block_size
    if blocks_needed_new > len(block_ids):
        new_blocks = block_manager.allocate(blocks_needed_new - len(block_ids))
        block_ids.extend(new_blocks)
        block_tables = torch.tensor(
            [block_ids + [0] * (max_blocks - len(block_ids))], dtype=torch.int32, device=device
        )

    context_lens_decode = torch.tensor([prefill_len], dtype=torch.int32, device=device)
    cu_seqlens_decode = torch.tensor([0, 1], dtype=torch.int32, device=device)
    position_ids_decode = torch.tensor([[prefill_len]], dtype=torch.long, device=device)

    kv_caches_paged_decode = [(key_indexer, value_indexer) for _ in range(config.num_hidden_layers)]

    print("\nDecode 参数:")
    print(f"  context_lens: {context_lens_decode.tolist()}")
    print(f"  cu_seqlens: {cu_seqlens_decode.tolist()}")
    print(f"  position_ids: {position_ids_decode.tolist()}")
    print(f"  input_token: {next_token_paged.item()}")

    with torch.no_grad():
        logits_paged_decode, _ = model(
            input_ids=next_token_paged.unsqueeze(0),
            position_ids=position_ids_decode,
            past_key_values=kv_caches_paged_decode,
            block_tables=block_tables,
            context_lens=context_lens_decode,
            cu_seqlens=cu_seqlens_decode,
            use_cache=False,
        )

    next_token_paged_2 = logits_paged_decode[-1, :].argmax()
    k_paged_decode = key_indexer[0]

    print(f"Paged 模式: next_token={next_token_paged_2.item()}")
    print(f"  Decode 后 K shape: {k_paged_decode.shape}")
    print(f"  位置 3 的 K[:5]: {k_paged_decode[block_ids[0], 3, 0, :5]}")

    print("\n=== 结果 ===")
    print(f"Decode token 匹配: {next_token_trad_2.item() == next_token_paged_2.item()}")
    print(
        f"位置 3 K 差异: {(k_trad_decode[0, 0, 3, :5] - k_paged_decode[block_ids[0], 3, 0, :5]).abs().max().item():.6f}"
    )


if __name__ == "__main__":
    test_kv_cache_content()
    test_compare_kv_generation()
