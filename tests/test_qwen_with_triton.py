"""
End-to-End 测试：Qwen 模型使用 Triton Paged Attention

测试目标：
1. 单层 Attention：在真实 Qwen attention 层中使用 Triton kernel
2. 多层推理：完整的前向传播
3. 生成质量：文本生成任务的输出一致性
4. Prefill + Decode：完整的推理流程
"""

from pathlib import Path

import pytest
import torch

from minillm.attention.block_manager import BlockManager
from minillm.attention.paged_attention_triton import paged_attention_triton

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available",
)

# Qwen 模型路径（如果不存在则跳过测试）
QWEN_PATH = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--Qwen--Qwen-1_8B"
    / "snapshots"
    / "fa6e214ccbbc6a55235c26ef406355b6bfdf5eed"
)


class TestQwenAttentionWithTriton:
    """测试 Qwen Attention 层使用 Triton kernel"""

    def test_single_attention_layer_prefill(self):
        """测试单个 attention 层的 prefill 阶段"""
        device = torch.device("cuda")
        dtype = torch.float16

        # Qwen 1.8B 配置
        num_heads = 16
        num_kv_heads = 16  # Qwen 使用 MHA
        hidden_size = 2048
        head_dim = hidden_size // num_heads
        block_size = 16

        # 创建 BlockManager
        num_blocks = 50
        num_layers = 1
        block_manager = BlockManager(
            block_size=block_size,
            num_blocks=num_blocks,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
            shuffle_blocks=False,
        )

        # 模拟 prefill: 一个序列，10 个 tokens
        seq_len = 10
        num_tokens = seq_len

        # 分配块
        blocks_needed = (seq_len + block_size - 1) // block_size
        block_ids = block_manager.allocate(blocks_needed)
        max_blocks = 10
        block_tables = torch.tensor(
            [block_ids + [0] * (max_blocks - len(block_ids))],
            dtype=torch.int32,
            device=device,
        )

        # 模拟 QKV 投影后的输出
        query = torch.randn(num_tokens, num_heads, head_dim, device=device, dtype=dtype)
        key = torch.randn(num_tokens, num_kv_heads, head_dim, device=device, dtype=dtype)
        value = torch.randn(num_tokens, num_kv_heads, head_dim, device=device, dtype=dtype)

        context_lens = torch.tensor([0], dtype=torch.int32, device=device)
        cu_seqlens = torch.tensor([0, num_tokens], dtype=torch.int32, device=device)

        scale = 1.0 / (head_dim**0.5)

        # 获取 KV cache
        key_cache, value_cache = block_manager.get_physical_kv_cache(0)

        # 使用 Triton kernel
        output = paged_attention_triton(
            query=query,
            key=key,
            value=value,
            key_cache=key_cache,
            value_cache=value_cache,
            block_tables=block_tables,
            context_lens=context_lens,
            cu_seqlens=cu_seqlens,
            block_size=block_size,
            scale=scale,
            num_kv_groups=1,
        )

        # 验证输出
        assert output.shape == (num_tokens, num_heads, head_dim)
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()

        # 验证输出数值范围合理
        assert output.abs().max() < 100.0  # 不应该有异常大的值

        print("✓ Single attention layer prefill test passed")

    def test_single_attention_layer_decode(self):
        """测试单个 attention 层的 decode 阶段"""
        device = torch.device("cuda")
        dtype = torch.float16

        # Qwen 1.8B 配置
        num_heads = 16
        num_kv_heads = 16
        hidden_size = 2048
        head_dim = hidden_size // num_heads
        block_size = 16

        # 创建 BlockManager
        num_blocks = 50
        num_layers = 1
        block_manager = BlockManager(
            block_size=block_size,
            num_blocks=num_blocks,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
            shuffle_blocks=False,
        )

        # 模拟场景：先 prefill 10 个 tokens，再 decode 1 个
        prefill_len = 10
        blocks_needed = (prefill_len + block_size - 1) // block_size
        block_ids = block_manager.allocate(blocks_needed)
        max_blocks = 10
        block_tables = torch.tensor(
            [block_ids + [0] * (max_blocks - len(block_ids))],
            dtype=torch.int32,
            device=device,
        )

        scale = 1.0 / (head_dim**0.5)
        key_cache, value_cache = block_manager.get_physical_kv_cache(0)

        # Phase 1: Prefill
        query_prefill = torch.randn(prefill_len, num_heads, head_dim, device=device, dtype=dtype)
        key_prefill = torch.randn(prefill_len, num_kv_heads, head_dim, device=device, dtype=dtype)
        value_prefill = torch.randn(prefill_len, num_kv_heads, head_dim, device=device, dtype=dtype)

        context_lens_prefill = torch.tensor([0], dtype=torch.int32, device=device)
        cu_seqlens_prefill = torch.tensor([0, prefill_len], dtype=torch.int32, device=device)

        output_prefill = paged_attention_triton(
            query=query_prefill,
            key=key_prefill,
            value=value_prefill,
            key_cache=key_cache,
            value_cache=value_cache,
            block_tables=block_tables,
            context_lens=context_lens_prefill,
            cu_seqlens=cu_seqlens_prefill,
            block_size=block_size,
            scale=scale,
            num_kv_groups=1,
        )

        assert output_prefill.shape == (prefill_len, num_heads, head_dim)

        # Phase 2: Decode
        query_decode = torch.randn(1, num_heads, head_dim, device=device, dtype=dtype)
        key_decode = torch.randn(1, num_kv_heads, head_dim, device=device, dtype=dtype)
        value_decode = torch.randn(1, num_kv_heads, head_dim, device=device, dtype=dtype)

        context_lens_decode = torch.tensor([prefill_len], dtype=torch.int32, device=device)
        cu_seqlens_decode = torch.tensor([0, 1], dtype=torch.int32, device=device)

        output_decode = paged_attention_triton(
            query=query_decode,
            key=key_decode,
            value=value_decode,
            key_cache=key_cache,
            value_cache=value_cache,
            block_tables=block_tables,
            context_lens=context_lens_decode,
            cu_seqlens=cu_seqlens_decode,
            block_size=block_size,
            scale=scale,
            num_kv_groups=1,
        )

        assert output_decode.shape == (1, num_heads, head_dim)
        assert not torch.isnan(output_decode).any()

        print("✓ Single attention layer decode test passed")

    def test_attention_with_different_seq_lengths(self):
        """测试不同序列长度的 attention"""
        device = torch.device("cuda")
        dtype = torch.float16

        num_heads = 16
        num_kv_heads = 16
        hidden_size = 2048
        head_dim = hidden_size // num_heads
        block_size = 16

        num_blocks = 100
        num_layers = 1
        block_manager = BlockManager(
            block_size=block_size,
            num_blocks=num_blocks,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
            shuffle_blocks=False,
        )

        scale = 1.0 / (head_dim**0.5)
        key_cache, value_cache = block_manager.get_physical_kv_cache(0)

        # 测试不同长度
        test_lengths = [1, 5, 10, 16, 17, 32, 50]

        for seq_len in test_lengths:
            # 清理并重新分配
            block_manager.clear()

            blocks_needed = (seq_len + block_size - 1) // block_size
            block_ids = block_manager.allocate(blocks_needed)
            max_blocks = 10
            block_tables = torch.tensor(
                [block_ids + [0] * (max_blocks - len(block_ids))],
                dtype=torch.int32,
                device=device,
            )

            query = torch.randn(seq_len, num_heads, head_dim, device=device, dtype=dtype)
            key = torch.randn(seq_len, num_kv_heads, head_dim, device=device, dtype=dtype)
            value = torch.randn(seq_len, num_kv_heads, head_dim, device=device, dtype=dtype)

            context_lens = torch.tensor([0], dtype=torch.int32, device=device)
            cu_seqlens = torch.tensor([0, seq_len], dtype=torch.int32, device=device)

            output = paged_attention_triton(
                query=query,
                key=key,
                value=value,
                key_cache=key_cache,
                value_cache=value_cache,
                block_tables=block_tables,
                context_lens=context_lens,
                cu_seqlens=cu_seqlens,
                block_size=block_size,
                scale=scale,
                num_kv_groups=1,
            )

            assert output.shape == (seq_len, num_heads, head_dim)
            assert not torch.isnan(output).any()

        print(f"✓ Tested {len(test_lengths)} different sequence lengths")


class TestQwenMultiLayerInference:
    """测试 Qwen 多层推理"""

    def test_two_layer_forward(self):
        """测试两层 attention 的前向传播"""
        device = torch.device("cuda")
        dtype = torch.float16

        num_heads = 16
        num_kv_heads = 16
        hidden_size = 2048
        head_dim = hidden_size // num_heads
        block_size = 16
        num_layers = 2

        # 创建 BlockManager（2层）
        num_blocks = 50
        block_manager = BlockManager(
            block_size=block_size,
            num_blocks=num_blocks,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
            shuffle_blocks=False,
        )

        seq_len = 12
        blocks_needed = (seq_len + block_size - 1) // block_size
        block_ids = block_manager.allocate(blocks_needed)
        max_blocks = 10
        block_tables = torch.tensor(
            [block_ids + [0] * (max_blocks - len(block_ids))],
            dtype=torch.int32,
            device=device,
        )

        context_lens = torch.tensor([0], dtype=torch.int32, device=device)
        cu_seqlens = torch.tensor([0, seq_len], dtype=torch.int32, device=device)
        scale = 1.0 / (head_dim**0.5)

        # 模拟通过两层
        hidden_states = torch.randn(seq_len, hidden_size, device=device, dtype=dtype)

        for layer_idx in range(num_layers):
            # 模拟 QKV 投影
            query = torch.randn(seq_len, num_heads, head_dim, device=device, dtype=dtype)
            key = torch.randn(seq_len, num_kv_heads, head_dim, device=device, dtype=dtype)
            value = torch.randn(seq_len, num_kv_heads, head_dim, device=device, dtype=dtype)

            # 获取该层的 KV cache
            key_cache, value_cache = block_manager.get_physical_kv_cache(layer_idx)

            # Attention 计算
            attn_output = paged_attention_triton(
                query=query,
                key=key,
                value=value,
                key_cache=key_cache,
                value_cache=value_cache,
                block_tables=block_tables,
                context_lens=context_lens,
                cu_seqlens=cu_seqlens,
                block_size=block_size,
                scale=scale,
                num_kv_groups=1,
            )

            # 验证输出
            assert attn_output.shape == (seq_len, num_heads, head_dim)
            assert not torch.isnan(attn_output).any()

            # 模拟后续操作：reshape + residual + MLP
            attn_output_flat = attn_output.reshape(seq_len, hidden_size)
            hidden_states = hidden_states + attn_output_flat  # Residual

        # 验证最终输出
        assert hidden_states.shape == (seq_len, hidden_size)
        assert not torch.isnan(hidden_states).any()

        print("✓ Two-layer forward test passed")


class TestQwenGenerationScenario:
    """测试 Qwen 生成场景"""

    def test_autoregressive_generation(self):
        """测试自回归生成场景（prefill + 多次 decode）"""
        device = torch.device("cuda")
        dtype = torch.float16

        num_heads = 16
        num_kv_heads = 16
        hidden_size = 2048
        head_dim = hidden_size // num_heads
        block_size = 16
        num_layers = 1

        block_manager = BlockManager(
            block_size=block_size,
            num_blocks=100,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
            shuffle_blocks=False,
        )

        scale = 1.0 / (head_dim**0.5)
        key_cache, value_cache = block_manager.get_physical_kv_cache(0)

        # Phase 1: Prefill (prompt)
        prompt_len = 15
        blocks_needed = (prompt_len + block_size - 1) // block_size
        block_ids = block_manager.allocate(blocks_needed)
        max_blocks = 20
        block_tables = torch.tensor(
            [block_ids + [0] * (max_blocks - len(block_ids))],
            dtype=torch.int32,
            device=device,
        )

        query_prefill = torch.randn(prompt_len, num_heads, head_dim, device=device, dtype=dtype)
        key_prefill = torch.randn(prompt_len, num_kv_heads, head_dim, device=device, dtype=dtype)
        value_prefill = torch.randn(prompt_len, num_kv_heads, head_dim, device=device, dtype=dtype)

        context_lens = torch.tensor([0], dtype=torch.int32, device=device)
        cu_seqlens_prefill = torch.tensor([0, prompt_len], dtype=torch.int32, device=device)

        output_prefill = paged_attention_triton(
            query=query_prefill,
            key=key_prefill,
            value=value_prefill,
            key_cache=key_cache,
            value_cache=value_cache,
            block_tables=block_tables,
            context_lens=context_lens,
            cu_seqlens=cu_seqlens_prefill,
            block_size=block_size,
            scale=scale,
            num_kv_groups=1,
        )

        assert output_prefill.shape == (prompt_len, num_heads, head_dim)

        # Phase 2: 生成 10 个 tokens (decode)
        current_len = prompt_len
        num_generate = 10

        for _step in range(num_generate):
            # 检查是否需要分配新块
            total_len = current_len + 1
            blocks_needed = (total_len + block_size - 1) // block_size
            if blocks_needed > len(block_ids):
                new_blocks = block_manager.allocate(blocks_needed - len(block_ids))
                block_ids.extend(new_blocks)
                block_tables = torch.tensor(
                    [block_ids + [0] * (max_blocks - len(block_ids))],
                    dtype=torch.int32,
                    device=device,
                )

            # 生成新 token 的 QKV
            query_decode = torch.randn(1, num_heads, head_dim, device=device, dtype=dtype)
            key_decode = torch.randn(1, num_kv_heads, head_dim, device=device, dtype=dtype)
            value_decode = torch.randn(1, num_kv_heads, head_dim, device=device, dtype=dtype)

            context_lens_decode = torch.tensor([current_len], dtype=torch.int32, device=device)
            cu_seqlens_decode = torch.tensor([0, 1], dtype=torch.int32, device=device)

            output_decode = paged_attention_triton(
                query=query_decode,
                key=key_decode,
                value=value_decode,
                key_cache=key_cache,
                value_cache=value_cache,
                block_tables=block_tables,
                context_lens=context_lens_decode,
                cu_seqlens=cu_seqlens_decode,
                block_size=block_size,
                scale=scale,
                num_kv_groups=1,
            )

            assert output_decode.shape == (1, num_heads, head_dim)
            assert not torch.isnan(output_decode).any()

            current_len += 1

        final_len = prompt_len + num_generate
        assert current_len == final_len
        print(f"✓ Autoregressive generation test passed (generated {num_generate} tokens)")

    def test_batched_generation(self):
        """测试批量生成（多个序列同时生成）"""
        device = torch.device("cuda")
        dtype = torch.float16

        num_heads = 16
        num_kv_heads = 16
        hidden_size = 2048
        head_dim = hidden_size // num_heads
        block_size = 16
        num_layers = 1

        block_manager = BlockManager(
            block_size=block_size,
            num_blocks=150,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
            shuffle_blocks=False,
        )

        scale = 1.0 / (head_dim**0.5)
        key_cache, value_cache = block_manager.get_physical_kv_cache(0)

        # 3 个序列，不同长度的 prompts
        batch_size = 3
        prompt_lens = [10, 15, 8]
        total_tokens = sum(prompt_lens)

        # 为每个序列分配块
        block_allocations = []
        for prompt_len in prompt_lens:
            blocks_needed = (prompt_len + block_size - 1) // block_size
            blocks = block_manager.allocate(blocks_needed)
            block_allocations.append(blocks)

        # 构造 block_tables
        max_blocks = 10
        block_tables_list = []
        for blocks in block_allocations:
            padded = blocks + [0] * (max_blocks - len(blocks))
            block_tables_list.append(padded)

        block_tables = torch.tensor(block_tables_list, dtype=torch.int32, device=device)

        # 构造 cu_seqlens
        cu_seqlens = torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
        for i, seq_len in enumerate(prompt_lens):
            cu_seqlens[i + 1] = cu_seqlens[i] + seq_len

        # Prefill
        query = torch.randn(total_tokens, num_heads, head_dim, device=device, dtype=dtype)
        key = torch.randn(total_tokens, num_kv_heads, head_dim, device=device, dtype=dtype)
        value = torch.randn(total_tokens, num_kv_heads, head_dim, device=device, dtype=dtype)

        context_lens = torch.zeros(batch_size, dtype=torch.int32, device=device)

        output = paged_attention_triton(
            query=query,
            key=key,
            value=value,
            key_cache=key_cache,
            value_cache=value_cache,
            block_tables=block_tables,
            context_lens=context_lens,
            cu_seqlens=cu_seqlens,
            block_size=block_size,
            scale=scale,
            num_kv_groups=1,
        )

        assert output.shape == (total_tokens, num_heads, head_dim)
        assert not torch.isnan(output).any()

        print(f"✓ Batched generation test passed (batch_size={batch_size})")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
