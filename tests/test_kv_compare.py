"""
对比传统模式和 Paged 模式的中间 K/V 值
"""

import os
from pathlib import Path

import pytest
import torch

from minillm.attention.block_manager import BlockManager
from minillm.config.qwen3_5_config import Qwen3_5Config
from minillm.models.qwen3_5 import Qwen3_5ForCausalLM
from minillm.models.qwen3_5.loader import load_weights_from_hf


def find_qwen_model():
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


def test_compare_kv_generation():
    """对比两种模式生成的 K/V 值"""

    model_path = find_qwen_model()
    if model_path is None:
        pytest.skip("Qwen model not found")

    device = torch.device("cuda")
    dtype = torch.float16

    print(f"\n加载模型: {model_path}")

    import json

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

    class LayerCacheIndexer:
        def __init__(self, block_manager, num_layers):
            self.block_manager = block_manager
            self.num_layers = num_layers
            self._cache_type = None

        def __getitem__(self, layer_idx):
            if self._cache_type == "key":
                cache, _ = self.block_manager.get_physical_kv_cache(layer_idx)
            else:
                _, cache = self.block_manager.get_physical_kv_cache(layer_idx)
            return cache

    key_indexer = LayerCacheIndexer(block_manager, config.num_hidden_layers)
    key_indexer._cache_type = "key"
    value_indexer = LayerCacheIndexer(block_manager, config.num_hidden_layers)
    value_indexer._cache_type = "value"

    kv_caches_paged = [(key_indexer, value_indexer) for _ in range(config.num_hidden_layers)]

    with torch.no_grad():
        logits_paged, _ = model(
            input_ids=input_ids_prefill.view(-1),
            position_ids=position_ids_prefill,
            kv_caches=kv_caches_paged,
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
            kv_caches=kv_caches_trad,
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
            kv_caches=kv_caches_paged_decode,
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
    test_compare_kv_generation()
