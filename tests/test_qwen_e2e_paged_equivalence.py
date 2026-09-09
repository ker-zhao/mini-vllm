"""
端到端测试：Qwen 模型使用 Paged Attention vs 传统 KV Cache 的完全等价性

测试目标：
1. 加载真实的 Qwen 权重
2. 对比使用 Paged Attention 和传统 KV Cache 两种模式
3. 验证 logits 完全一致
4. 验证生成的 token 序列完全一致
5. 测试多种场景：prefill、decode、多步生成、不同长度

测试方法：
- 版本 A：传统模式（不使用 paged attention）
- 版本 B：Paged Attention 模式（使用 Triton kernel）
- 确保两个版本使用完全相同的权重（共享权重，不复制）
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

# Qwen 模型路径（按优先级尝试）
QWEN_MODEL_PATHS = [
    # 环境变量指定的路径
    os.environ.get("QWEN_MODEL_PATH", ""),
    # Qwen3.5-0.8B
    str(
        Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3.5-0.8B" / "snapshots"
    ),
    # Qwen-1.8B
    str(Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen-1_8B" / "snapshots"),
]


def find_qwen_model():
    """查找可用的 Qwen 模型路径"""
    for model_path in QWEN_MODEL_PATHS:
        if not model_path:
            continue

        base_path = Path(model_path)

        if not base_path.exists():
            continue

        # 如果是 snapshots 目录，找第一个子目录
        if base_path.name == "snapshots":
            subdirs = [d for d in base_path.iterdir() if d.is_dir()]
            if subdirs:
                # 尝试第一个子目录
                candidate = subdirs[0]
                if (candidate / "config.json").exists():
                    return candidate

        # 检查是否包含 config.json
        if (base_path / "config.json").exists():
            return base_path

    return None


@pytest.fixture(scope="module")
def qwen_model_path():
    """获取 Qwen 模型路径"""
    path = find_qwen_model()
    if path is None:
        pytest.skip(f"Qwen model not found. Tried paths: {QWEN_MODEL_PATHS}")
    return path


@pytest.fixture(scope="module")
def loaded_model(qwen_model_path):
    """加载 Qwen 模型（只加载一次，所有测试共享）"""
    device = torch.device("cuda")
    dtype = torch.float16

    print(f"\n加载 Qwen 模型: {qwen_model_path}")

    # 从 HF config 创建配置
    import json

    config_path = qwen_model_path / "config.json"
    with config_path.open() as f:
        hf_config = json.load(f)

    # 处理多模态配置
    if "text_config" in hf_config:
        hf_config = hf_config["text_config"]

    # 修改 layer_types：将所有层都改为 full_attention（用于测试 paged attention）
    original_layer_types = hf_config.get("layer_types", [])
    num_layers = hf_config["num_hidden_layers"]

    # 如果有 layer_types，只使用 full_attention 层
    if original_layer_types:
        print("\n原始配置:")
        print(f"  - Linear attention 层: {original_layer_types.count('linear_attention')}")
        print(f"  - Full attention 层: {original_layer_types.count('full_attention')}")
        print("\n⚠️  为了测试 Paged Attention，将所有层改为 full_attention")

        # 创建只包含 full_attention 的 layer_types
        layer_types = ["full_attention"] * num_layers
    else:
        layer_types = []

    # 创建 Qwen3_5Config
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

    # 创建模型
    model = Qwen3_5ForCausalLM(config).to(device).to(dtype)
    model.eval()

    # 加载权重（只加载 full_attention 层的权重）
    load_weights_from_hf(model, qwen_model_path, verbose=False)

    print("\n✅ 模型加载完成")
    print(f"   - 层数: {config.num_hidden_layers}")
    print(f"   - 隐藏维度: {config.hidden_size}")
    print(f"   - 注意力头数: {config.num_attention_heads}")
    print(f"   - KV 头数: {config.num_key_value_heads}")
    print("   - 所有层都是: full_attention（用于测试 Paged Attention）")

    return model, config


class TestQwenE2EPagedEquivalence:
    """端到端测试：Paged Attention 与传统模式的等价性"""

    def _create_block_manager(
        self,
        config: Qwen3_5Config,
        max_seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> BlockManager:
        """创建 BlockManager"""
        block_size = 16
        # 计算需要的块数（每个序列的块数 + 一些余量）
        blocks_per_seq = (max_seq_len + block_size - 1) // block_size
        num_blocks = blocks_per_seq * 2 + 10  # 留些余量

        return BlockManager(
            block_size=block_size,
            num_blocks=num_blocks,
            num_layers=config.num_hidden_layers,
            num_kv_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            dtype=dtype,
            device=str(device),
            shuffle_blocks=False,
        )

    def _run_traditional_forward(
        self,
        model: Qwen3_5ForCausalLM,
        input_ids: torch.Tensor,
        kv_caches: list | None = None,
    ) -> tuple[torch.Tensor, list]:
        """运行传统模式的前向传播

        Args:
            model: 模型实例
            input_ids: [batch, seq_len] 输入 token IDs
            kv_caches: 之前的 KV cache（如果有）

        Returns:
            (logits, new_kv_caches)
        """
        with torch.no_grad():
            logits, new_kv_caches = model(
                input_ids=input_ids,
                kv_caches=kv_caches,
                use_cache=True,
            )
        return logits, new_kv_caches

    def _run_paged_forward(
        self,
        model: Qwen3_5ForCausalLM,
        input_ids: torch.Tensor,
        block_manager: BlockManager,
        block_tables: torch.Tensor,
        context_lens: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """运行 Paged Attention 模式的前向传播

        Args:
            model: 模型实例
            input_ids: [num_tokens] 输入 token IDs（扁平化）
            block_manager: 块管理器
            block_tables: [batch_size, max_num_blocks] 块表
            context_lens: [batch_size] 上下文长度（写入前的长度）
            cu_seqlens: [batch_size + 1] 累积序列长度
            position_ids: [1, num_tokens] position IDs（可选，如果为 None 则自动生成）

        Returns:
            logits: [num_tokens, vocab_size]
        """
        device = input_ids.device
        batch_size = block_tables.shape[0]

        # 生成 position_ids（如果未提供）
        if position_ids is None:
            position_ids_list = []
            for i in range(batch_size):
                context_len = int(context_lens[i].item())
                seq_start = int(cu_seqlens[i].item())
                seq_end = int(cu_seqlens[i + 1].item())
                seq_len = seq_end - seq_start

                # 为这个序列生成 position_ids
                for j in range(seq_len):
                    position_ids_list.append(context_len + j)

            position_ids = torch.tensor(position_ids_list, dtype=torch.long, device=device)
            # 转换为 [1, num_tokens] 形状（batch_size=1 用于 RoPE）
            position_ids = position_ids.unsqueeze(0)

        # 创建一个索引包装器，避免 torch.stack 创建副本
        # 当模型通过 key_cache[layer_idx] 索引时，返回该层的物理 cache
        class LayerCacheIndexer:
            def __init__(self, block_manager, num_layers):
                self.block_manager = block_manager
                self.num_layers = num_layers
                self._cache_type = None  # 'key' or 'value'

            def __getitem__(self, layer_idx):
                if self._cache_type == "key":
                    cache, _ = self.block_manager.get_physical_kv_cache(layer_idx)
                else:  # 'value'
                    _, cache = self.block_manager.get_physical_kv_cache(layer_idx)
                return cache

        # 创建 key 和 value 的索引器
        key_indexer = LayerCacheIndexer(block_manager, model.config.num_hidden_layers)
        key_indexer._cache_type = "key"
        value_indexer = LayerCacheIndexer(block_manager, model.config.num_hidden_layers)
        value_indexer._cache_type = "value"

        # 为每一层创建 kv_caches
        kv_caches = [(key_indexer, value_indexer) for _ in range(model.config.num_hidden_layers)]

        with torch.no_grad():
            logits, _ = model(
                input_ids=input_ids,
                position_ids=position_ids,
                kv_caches=kv_caches,
                block_tables=block_tables,
                context_lens=context_lens,
                cu_seqlens=cu_seqlens,
                use_cache=False,
            )
        return logits

    def test_prefill_logits_equivalence(self, loaded_model):
        """测试 1：Prefill 阶段 logits 等价性"""
        model, config = loaded_model
        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype

        # 测试配置
        batch_size = 1
        seq_len = 15

        # 创建输入（随机 token IDs）
        torch.manual_seed(42)
        input_ids = torch.randint(
            0, min(1000, config.vocab_size), (batch_size, seq_len), device=device
        )

        print("\n测试 Prefill 阶段等价性")
        print(f"  输入形状: {input_ids.shape}")
        print(f"  输入 tokens: {input_ids[0, :10].tolist()}...")

        # === 版本 A: 传统模式 ===
        logits_traditional, _ = self._run_traditional_forward(model, input_ids)

        # === 版本 B: Paged Attention 模式 ===
        block_manager = self._create_block_manager(config, seq_len, device, dtype)

        # 分配块
        blocks_needed = (seq_len + block_manager.block_size - 1) // block_manager.block_size
        block_ids = block_manager.allocate(blocks_needed)
        max_blocks = blocks_needed + 5
        block_tables = torch.tensor(
            [block_ids + [0] * (max_blocks - len(block_ids))],
            dtype=torch.int32,
            device=device,
        )

        context_lens = torch.tensor([0], dtype=torch.int32, device=device)
        cu_seqlens = torch.tensor([0, seq_len], dtype=torch.int32, device=device)

        # 扁平化输入
        input_ids_flat = input_ids.view(-1)

        logits_paged = self._run_paged_forward(
            model, input_ids_flat, block_manager, block_tables, context_lens, cu_seqlens
        )

        # === 验证等价性 ===
        logits_paged_reshaped = logits_paged.view(batch_size, seq_len, -1)

        # 计算差异
        max_diff = (logits_traditional - logits_paged_reshaped).abs().max().item()
        mean_diff = (logits_traditional - logits_paged_reshaped).abs().mean().item()

        print("\n  Logits 差异统计:")
        print(f"    最大差异: {max_diff:.6f}")
        print(f"    平均差异: {mean_diff:.6f}")

        # 检查生成的 token 是否一致
        next_token_traditional = logits_traditional[0, -1, :].argmax()
        next_token_paged = logits_paged_reshaped[0, -1, :].argmax()

        print("  生成的下一个 token:")
        print(f"    传统模式: {next_token_traditional.item()}")
        print(f"    Paged 模式: {next_token_paged.item()}")
        print(f"    是否一致: {next_token_traditional.item() == next_token_paged.item()}")

        # 断言：logits 应该非常接近（考虑 FP16 精度，放宽容差）
        torch.testing.assert_close(
            logits_traditional,
            logits_paged_reshaped,
            rtol=5e-2,
            atol=5e-2,
            msg="Prefill 阶段的 logits 不一致",
        )

        # 断言：生成的 token 应该完全相同
        assert (
            next_token_traditional.item() == next_token_paged.item()
        ), "Prefill 阶段生成的 token 不一致"

        print("\n✅ 测试通过：Prefill 阶段完全等价")

    def test_single_decode_equivalence(self, loaded_model):
        """测试 2：单步 Decode 等价性"""
        model, config = loaded_model
        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype

        # 测试配置
        batch_size = 1
        prefill_len = 10

        # 创建输入
        torch.manual_seed(43)
        input_ids_prefill = torch.randint(
            0, min(1000, config.vocab_size), (batch_size, prefill_len), device=device
        )

        print("\n测试单步 Decode 等价性")
        print(f"  Prefill 长度: {prefill_len}")

        # === 版本 A: 传统模式 ===
        # Prefill
        logits_trad_prefill, kv_caches_trad = self._run_traditional_forward(
            model, input_ids_prefill
        )
        next_token_trad = logits_trad_prefill[0, -1, :].argmax().unsqueeze(0).unsqueeze(0)

        # Decode 1 step
        logits_trad_decode, _ = self._run_traditional_forward(
            model, next_token_trad, kv_caches=kv_caches_trad
        )

        # === 版本 B: Paged Attention 模式 ===
        block_manager = self._create_block_manager(config, prefill_len + 10, device, dtype)

        # Prefill
        blocks_needed = (prefill_len + block_manager.block_size - 1) // block_manager.block_size
        block_ids = block_manager.allocate(blocks_needed)
        max_blocks = blocks_needed + 10
        block_tables = torch.tensor(
            [block_ids + [0] * (max_blocks - len(block_ids))],
            dtype=torch.int32,
            device=device,
        )

        context_lens_prefill = torch.tensor([0], dtype=torch.int32, device=device)
        cu_seqlens_prefill = torch.tensor([0, prefill_len], dtype=torch.int32, device=device)

        logits_paged_prefill = self._run_paged_forward(
            model,
            input_ids_prefill.view(-1),
            block_manager,
            block_tables,
            context_lens_prefill,
            cu_seqlens_prefill,
        )
        next_token_paged = logits_paged_prefill[-1, :].argmax()

        # Decode 1 step
        # 检查是否需要分配新块
        total_len = prefill_len + 1
        blocks_needed_new = (total_len + block_manager.block_size - 1) // block_manager.block_size
        if blocks_needed_new > len(block_ids):
            new_blocks = block_manager.allocate(blocks_needed_new - len(block_ids))
            block_ids.extend(new_blocks)
            block_tables = torch.tensor(
                [block_ids + [0] * (max_blocks - len(block_ids))],
                dtype=torch.int32,
                device=device,
            )

        context_lens_decode = torch.tensor([prefill_len], dtype=torch.int32, device=device)
        cu_seqlens_decode = torch.tensor([0, 1], dtype=torch.int32, device=device)

        logits_paged_decode = self._run_paged_forward(
            model,
            next_token_paged.unsqueeze(0),
            block_manager,
            block_tables,
            context_lens_decode,
            cu_seqlens_decode,
        )

        # === 验证等价性 ===
        # 验证 prefill 阶段的 token 一致
        assert next_token_trad.item() == next_token_paged.item(), "Prefill 阶段生成的 token 不一致"

        # 验证 decode 阶段的 logits
        max_diff = (logits_trad_decode - logits_paged_decode).abs().max().item()
        mean_diff = (logits_trad_decode - logits_paged_decode).abs().mean().item()

        print("\n  Decode logits 差异统计:")
        print(f"    最大差异: {max_diff:.6f}")
        print(f"    平均差异: {mean_diff:.6f}")

        # 检查 decode 生成的 token
        next_token_trad_2 = logits_trad_decode[0, -1, :].argmax()
        next_token_paged_2 = logits_paged_decode[-1, :].argmax()

        print("  Decode 生成的 token:")
        print(f"    传统模式: {next_token_trad_2.item()}")
        print(f"    Paged 模式: {next_token_paged_2.item()}")
        print(f"    是否一致: {next_token_trad_2.item() == next_token_paged_2.item()}")

        torch.testing.assert_close(
            logits_trad_decode,
            logits_paged_decode,
            rtol=1e-1,
            atol=1e-1,
            msg="Decode 阶段的 logits 不一致",
        )

        assert (
            next_token_trad_2.item() == next_token_paged_2.item()
        ), "Decode 阶段生成的 token 不一致"

        print("\n✅ 测试通过：单步 Decode 完全等价")

    def test_multi_step_generation_equivalence(self, loaded_model):
        """测试 3：多步自回归生成等价性"""
        model, config = loaded_model
        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype

        # 测试配置
        batch_size = 1
        prefill_len = 12
        num_generate = 30  # 生成 30 个 tokens

        # 创建输入
        torch.manual_seed(44)
        input_ids_prefill = torch.randint(
            0, min(1000, config.vocab_size), (batch_size, prefill_len), device=device
        )

        print("\n测试多步生成等价性")
        print(f"  Prefill 长度: {prefill_len}")
        print(f"  生成步数: {num_generate}")
        print(f"  输入 tokens: {input_ids_prefill[0, :10].tolist()}...")

        # === 版本 A: 传统模式 ===
        tokens_traditional = []
        logits_traditional_list = []

        # Prefill
        current_input = input_ids_prefill
        logits_trad, kv_caches_trad = self._run_traditional_forward(model, current_input)
        next_token = logits_trad[0, -1, :].argmax()
        tokens_traditional.append(next_token.item())
        logits_traditional_list.append(logits_trad[0, -1, :].cpu())

        # Generate
        for _ in range(num_generate - 1):
            current_input = next_token.unsqueeze(0).unsqueeze(0)
            logits_trad, kv_caches_trad = self._run_traditional_forward(
                model, current_input, kv_caches=kv_caches_trad
            )
            next_token = logits_trad[0, -1, :].argmax()
            tokens_traditional.append(next_token.item())
            logits_traditional_list.append(logits_trad[0, -1, :].cpu())

        # === 版本 B: Paged Attention 模式 ===
        tokens_paged = []
        logits_paged_list = []

        max_total_len = prefill_len + num_generate
        block_manager = self._create_block_manager(config, max_total_len, device, dtype)

        # Prefill
        blocks_needed = (prefill_len + block_manager.block_size - 1) // block_manager.block_size
        block_ids = block_manager.allocate(blocks_needed)
        max_blocks = (max_total_len + block_manager.block_size - 1) // block_manager.block_size + 5
        block_tables = torch.tensor(
            [block_ids + [0] * (max_blocks - len(block_ids))],
            dtype=torch.int32,
            device=device,
        )

        context_lens = torch.tensor([0], dtype=torch.int32, device=device)
        cu_seqlens = torch.tensor([0, prefill_len], dtype=torch.int32, device=device)

        logits_paged = self._run_paged_forward(
            model,
            input_ids_prefill.view(-1),
            block_manager,
            block_tables,
            context_lens,
            cu_seqlens,
        )
        next_token = logits_paged[-1, :].argmax()
        tokens_paged.append(next_token.item())
        logits_paged_list.append(logits_paged[-1, :].cpu())

        current_len = prefill_len

        # Generate
        for _ in range(num_generate - 1):
            # 检查是否需要分配新块
            total_len = current_len + 1
            blocks_needed_new = (
                total_len + block_manager.block_size - 1
            ) // block_manager.block_size
            if blocks_needed_new > len(block_ids):
                new_blocks = block_manager.allocate(blocks_needed_new - len(block_ids))
                block_ids.extend(new_blocks)
                block_tables = torch.tensor(
                    [block_ids + [0] * (max_blocks - len(block_ids))],
                    dtype=torch.int32,
                    device=device,
                )

            context_lens = torch.tensor([current_len], dtype=torch.int32, device=device)
            cu_seqlens = torch.tensor([0, 1], dtype=torch.int32, device=device)

            logits_paged = self._run_paged_forward(
                model,
                next_token.unsqueeze(0),
                block_manager,
                block_tables,
                context_lens,
                cu_seqlens,
            )
            next_token = logits_paged[-1, :].argmax()
            tokens_paged.append(next_token.item())
            logits_paged_list.append(logits_paged[-1, :].cpu())
            current_len += 1

        # === 验证等价性 ===
        # 逐步验证 token
        tokens_match = [t1 == t2 for t1, t2 in zip(tokens_traditional, tokens_paged, strict=False)]
        num_match = sum(tokens_match)
        match_rate = num_match / len(tokens_traditional)

        print("\n  生成结果:")
        print(f"    总步数: {len(tokens_traditional)}")
        print(f"    匹配步数: {num_match}")
        print(f"    匹配率: {match_rate * 100:.1f}%")

        # 显示前 20 个 token 的对比
        print("\n  前 20 个生成的 tokens 对比:")
        for i in range(min(20, len(tokens_traditional))):
            match_symbol = "✓" if tokens_match[i] else "✗"
            print(
                f"    步骤 {i+1:2d}: 传统={tokens_traditional[i]:5d}, "
                f"Paged={tokens_paged[i]:5d} {match_symbol}"
            )

        # 如果有不匹配，显示第一个不匹配的位置
        if num_match < len(tokens_traditional):
            first_mismatch = tokens_match.index(False)
            print(f"\n  ⚠️ 第一个不匹配位置: 步骤 {first_mismatch + 1}")
            print(f"     传统模式 token: {tokens_traditional[first_mismatch]}")
            print(f"     Paged 模式 token: {tokens_paged[first_mismatch]}")

            # 显示该位置的 logits 差异
            logits_diff = (
                logits_traditional_list[first_mismatch] - logits_paged_list[first_mismatch]
            ).abs()
            print(f"     Logits 最大差异: {logits_diff.max().item():.6f}")
            print(f"     Logits 平均差异: {logits_diff.mean().item():.6f}")

        # 断言：所有生成的 token 应该完全相同
        assert (
            tokens_traditional == tokens_paged
        ), f"生成的 token 序列不一致，匹配率: {match_rate * 100:.1f}%"

        # 验证最后几步的 logits 差异
        for i in range(-5, 0):
            logits_diff = (logits_traditional_list[i] - logits_paged_list[i]).abs()
            max_diff = logits_diff.max().item()
            mean_diff = logits_diff.mean().item()
            print(
                f"  步骤 {len(tokens_traditional) + i + 1} logits 差异: "
                f"max={max_diff:.6f}, mean={mean_diff:.6f}"
            )

        print("\n✅ 测试通过：多步生成完全等价")

    def test_different_prompt_lengths(self, loaded_model):
        """测试 4：不同长度 prompt 的等价性"""
        model, config = loaded_model
        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype

        test_lengths = [5, 20, 50, 100]
        batch_size = 1

        print("\n测试不同长度 prompt 的等价性")

        for seq_len in test_lengths:
            print(f"\n  测试长度: {seq_len}")

            # 创建输入
            torch.manual_seed(45 + seq_len)
            input_ids = torch.randint(
                0, min(1000, config.vocab_size), (batch_size, seq_len), device=device
            )

            # === 版本 A: 传统模式 ===
            logits_traditional, _ = self._run_traditional_forward(model, input_ids)

            # === 版本 B: Paged Attention 模式 ===
            block_manager = self._create_block_manager(config, seq_len, device, dtype)

            blocks_needed = (seq_len + block_manager.block_size - 1) // block_manager.block_size
            block_ids = block_manager.allocate(blocks_needed)
            max_blocks = blocks_needed + 5
            block_tables = torch.tensor(
                [block_ids + [0] * (max_blocks - len(block_ids))],
                dtype=torch.int32,
                device=device,
            )

            context_lens = torch.tensor([0], dtype=torch.int32, device=device)
            cu_seqlens = torch.tensor([0, seq_len], dtype=torch.int32, device=device)

            logits_paged = self._run_paged_forward(
                model,
                input_ids.view(-1),
                block_manager,
                block_tables,
                context_lens,
                cu_seqlens,
            )

            # === 验证等价性 ===
            logits_paged_reshaped = logits_paged.view(batch_size, seq_len, -1)

            max_diff = (logits_traditional - logits_paged_reshaped).abs().max().item()
            mean_diff = (logits_traditional - logits_paged_reshaped).abs().mean().item()

            # 检查生成的 token
            next_token_traditional = logits_traditional[0, -1, :].argmax()
            next_token_paged = logits_paged_reshaped[0, -1, :].argmax()
            token_match = next_token_traditional.item() == next_token_paged.item()

            print(f"    Logits 差异: max={max_diff:.6f}, mean={mean_diff:.6f}")
            print(
                f"    生成 token: 传统={next_token_traditional.item()}, "
                f"Paged={next_token_paged.item()}, 匹配={token_match}"
            )

            # 断言
            torch.testing.assert_close(
                logits_traditional,
                logits_paged_reshaped,
                rtol=5e-2,
                atol=5e-2,
                msg=f"长度 {seq_len} 的 logits 不一致",
            )

            assert token_match, f"长度 {seq_len} 的生成 token 不一致"

        print("\n✅ 测试通过：所有长度的 prompt 都完全等价")

    def test_batched_prefill_equivalence(self, loaded_model):
        """测试 5：批量 Prefill 等价性（可选）"""
        model, config = loaded_model
        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype

        # 测试配置
        batch_size = 2
        seq_lens = [10, 15]

        print("\n测试批量 Prefill 等价性")
        print(f"  批量大小: {batch_size}")
        print(f"  序列长度: {seq_lens}")

        # 创建输入
        torch.manual_seed(46)
        input_ids_list = []
        for seq_len in seq_lens:
            input_ids = torch.randint(0, min(1000, config.vocab_size), (1, seq_len), device=device)
            input_ids_list.append(input_ids)

        # === 版本 A: 传统模式（逐个处理）===
        logits_traditional_list = []
        for input_ids in input_ids_list:
            logits, _ = self._run_traditional_forward(model, input_ids)
            logits_traditional_list.append(logits)

        # === 版本 B: Paged Attention 模式（批量处理）===
        max_seq_len = max(seq_lens)
        block_manager = self._create_block_manager(config, max_seq_len * batch_size, device, dtype)

        # 为每个序列分配块
        block_allocations = []
        for seq_len in seq_lens:
            blocks_needed = (seq_len + block_manager.block_size - 1) // block_manager.block_size
            blocks = block_manager.allocate(blocks_needed)
            block_allocations.append(blocks)

        # 构造 block_tables
        max_blocks = max(len(blocks) for blocks in block_allocations) + 5
        block_tables_list = []
        for blocks in block_allocations:
            padded = blocks + [0] * (max_blocks - len(blocks))
            block_tables_list.append(padded)

        block_tables = torch.tensor(block_tables_list, dtype=torch.int32, device=device)

        # 构造 cu_seqlens
        cu_seqlens = torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
        for i, seq_len in enumerate(seq_lens):
            cu_seqlens[i + 1] = cu_seqlens[i] + seq_len

        # 拼接输入
        input_ids_flat = torch.cat([ids.view(-1) for ids in input_ids_list], dim=0)

        context_lens = torch.zeros(batch_size, dtype=torch.int32, device=device)

        logits_paged = self._run_paged_forward(
            model,
            input_ids_flat,
            block_manager,
            block_tables,
            context_lens,
            cu_seqlens,
        )

        # === 验证等价性 ===
        # 拆分 logits_paged
        logits_paged_list = []
        start_idx = 0
        for seq_len in seq_lens:
            end_idx = start_idx + seq_len
            logits_paged_list.append(logits_paged[start_idx:end_idx].unsqueeze(0))
            start_idx = end_idx

        # 逐个序列对比
        for i, (logits_trad, logits_paged_seq) in enumerate(
            zip(logits_traditional_list, logits_paged_list, strict=False)
        ):
            max_diff = (logits_trad - logits_paged_seq).abs().max().item()
            mean_diff = (logits_trad - logits_paged_seq).abs().mean().item()

            next_token_trad = logits_trad[0, -1, :].argmax()
            next_token_paged = logits_paged_seq[0, -1, :].argmax()
            token_match = next_token_trad.item() == next_token_paged.item()

            print(f"\n  序列 {i+1} (长度={seq_lens[i]}):")
            print(f"    Logits 差异: max={max_diff:.6f}, mean={mean_diff:.6f}")
            print(
                f"    生成 token: 传统={next_token_trad.item()}, "
                f"Paged={next_token_paged.item()}, 匹配={token_match}"
            )

            torch.testing.assert_close(
                logits_trad,
                logits_paged_seq,
                rtol=5e-2,
                atol=5e-2,
                msg=f"序列 {i+1} 的 logits 不一致",
            )

            assert token_match, f"序列 {i+1} 的生成 token 不一致"

        print("\n✅ 测试通过：批量 Prefill 完全等价")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
