"""
最小化调试测试：定位 Decode 阶段 bug
"""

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


def find_qwen_model():
    """查找可用的 Qwen 模型路径"""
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


def test_minimal_decode_debug():
    """最小化测试：1 token prefill + 1 token decode"""

    # 加载模型
    model_path = find_qwen_model()
    if model_path is None:
        pytest.skip("Qwen model not found")

    device = torch.device("cuda")
    dtype = torch.float16

    print(f"\n加载模型: {model_path}")

    # 创建配置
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

    print(f"模型配置: layers={config.num_hidden_layers}, hidden={config.hidden_size}")

    # === 测试场景：1 token prefill + 1 token decode ===
    prefill_len = 5
    torch.manual_seed(100)
    input_ids_prefill = torch.randint(
        0, min(1000, config.vocab_size), (1, prefill_len), device=device
    )

    print(f"\n=== 场景: {prefill_len} tokens prefill + 1 token decode ===")
    print(f"输入 tokens: {input_ids_prefill[0].tolist()}")

    # === 传统模式 ===
    print("\n--- 传统模式 ---")
    with torch.no_grad():
        logits_trad_prefill, kv_caches_trad = model(
            input_ids=input_ids_prefill,
            use_cache=True,
        )

    next_token_trad = logits_trad_prefill[0, -1, :].argmax()
    print(f"Prefill 生成 token: {next_token_trad.item()}")

    # Decode 1 step
    with torch.no_grad():
        logits_trad_decode, kv_caches_trad = model(
            input_ids=next_token_trad.unsqueeze(0).unsqueeze(0),
            kv_caches=kv_caches_trad,
            use_cache=True,
        )

    next_token_trad_2 = logits_trad_decode[0, -1, :].argmax()
    print(f"Decode 生成 token: {next_token_trad_2.item()}")

    # 检查 KV cache 的值（第一层，前几个值）
    k_trad, v_trad = kv_caches_trad[0]
    print(f"传统模式 KV cache 形状: K={k_trad.shape}, V={v_trad.shape}")
    print(f"传统模式 K[0,0,0,:5]: {k_trad[0, 0, 0, :5]}")

    # === Paged Attention 模式 ===
    print("\n--- Paged Attention 模式 ---")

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
    print(f"block_tables: {block_tables[0, :5].tolist()}...")

    context_lens_prefill = torch.tensor([0], dtype=torch.int32, device=device)
    cu_seqlens_prefill = torch.tensor([0, prefill_len], dtype=torch.int32, device=device)
    position_ids_prefill = torch.arange(prefill_len, device=device).unsqueeze(0)

    print(
        f"Prefill: context_lens={context_lens_prefill.tolist()}, cu_seqlens={cu_seqlens_prefill.tolist()}"
    )

    # 获取 KV cache 引用
    key_caches = []
    value_caches = []
    for layer_idx in range(config.num_hidden_layers):
        key_cache, value_cache = block_manager.get_physical_kv_cache(layer_idx)
        key_caches.append(key_cache)
        value_caches.append(value_cache)

    key_cache_all = torch.stack(key_caches, dim=0)
    value_cache_all = torch.stack(value_caches, dim=0)

    # 创建 kv_caches（每层独立）
    kv_caches_paged = [(key_cache_all, value_cache_all) for _ in range(config.num_hidden_layers)]

    with torch.no_grad():
        logits_paged_prefill, _ = model(
            input_ids=input_ids_prefill.view(-1),
            position_ids=position_ids_prefill,
            kv_caches=kv_caches_paged,
            block_tables=block_tables,
            context_lens=context_lens_prefill,
            cu_seqlens=cu_seqlens_prefill,
            use_cache=False,
        )

    next_token_paged = logits_paged_prefill[-1, :].argmax()
    print(f"Prefill 生成 token: {next_token_paged.item()}")

    # 检查 prefill 后的 KV cache
    print(f"Paged 模式 KV cache 形状: K={key_cache_all.shape}")
    print(f"Paged 模式 K[0,block_ids[0],0,0,:5]: {key_cache_all[0, block_ids[0], 0, 0, :5]}")

    # Decode 1 step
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
        print(f"Decode 分配新 block: {new_blocks}")

    context_lens_decode = torch.tensor([prefill_len], dtype=torch.int32, device=device)
    cu_seqlens_decode = torch.tensor([0, 1], dtype=torch.int32, device=device)
    position_ids_decode = torch.tensor([[prefill_len]], dtype=torch.long, device=device)

    print(
        f"Decode: context_lens={context_lens_decode.tolist()}, cu_seqlens={cu_seqlens_decode.tolist()}"
    )
    print(f"        position_ids={position_ids_decode.tolist()}")

    # 重新获取 KV cache（因为可能分配了新 block）
    key_caches = []
    value_caches = []
    for layer_idx in range(config.num_hidden_layers):
        key_cache, value_cache = block_manager.get_physical_kv_cache(layer_idx)
        key_caches.append(key_cache)
        value_caches.append(value_cache)

    key_cache_all = torch.stack(key_caches, dim=0)
    value_cache_all = torch.stack(value_caches, dim=0)

    # 重新创建 kv_caches
    kv_caches_paged = [(key_cache_all, value_cache_all) for _ in range(config.num_hidden_layers)]

    with torch.no_grad():
        logits_paged_decode, _ = model(
            input_ids=next_token_paged.unsqueeze(0),
            position_ids=position_ids_decode,
            kv_caches=kv_caches_paged,
            block_tables=block_tables,
            context_lens=context_lens_decode,
            cu_seqlens=cu_seqlens_decode,
            use_cache=False,
        )

    next_token_paged_2 = logits_paged_decode[-1, :].argmax()
    print(f"Decode 生成 token: {next_token_paged_2.item()}")

    # === 对比结果 ===
    print("\n=== 结果对比 ===")
    print(
        f"Prefill token 匹配: {next_token_trad.item()} == {next_token_paged.item()} ? {next_token_trad.item() == next_token_paged.item()}"
    )
    print(
        f"Decode token 匹配: {next_token_trad_2.item()} == {next_token_paged_2.item()} ? {next_token_trad_2.item() == next_token_paged_2.item()}"
    )

    # 计算 logits 差异
    max_diff = (logits_trad_decode - logits_paged_decode).abs().max().item()
    mean_diff = (logits_trad_decode - logits_paged_decode).abs().mean().item()
    print(f"Decode logits 差异: max={max_diff:.6f}, mean={mean_diff:.6f}")

    assert next_token_trad.item() == next_token_paged.item(), "Prefill token 不匹配"
    assert next_token_trad_2.item() == next_token_paged_2.item(), "Decode token 不匹配"


if __name__ == "__main__":
    test_minimal_decode_debug()
