"""
End-to-End 集成测试：Triton Paged Attention Kernel 与 BlockManager、Qwen 模型的集成

测试目标：
1. BlockManager 集成：验证物理块分配 + Triton kernel 读写
2. KV Cache 生命周期：完整的 cache 分配、使用、释放流程
3. 多轮对话场景：模拟真实的 prefill + decode 推理流程
4. 与 naive 实现对比：确保输出一致性
"""

import pytest
import torch

from minillm.attention.block_manager import BlockManager
from minillm.attention.paged_attention_naive import paged_attention_naive
from minillm.attention.paged_attention_triton import paged_attention_triton

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available",
)


class TestBlockManagerIntegration:
    """测试 Triton kernel 与 BlockManager 的集成"""

    def test_block_allocation_and_triton_write(self):
        """测试块分配 + Triton kernel 写入"""
        # 创建 BlockManager
        block_size = 16
        num_blocks = 20
        num_layers = 2
        num_heads = 8
        head_dim = 128
        device = torch.device("cuda")
        dtype = torch.float16

        block_manager = BlockManager(
            block_size=block_size,
            num_blocks=num_blocks,
            num_layers=num_layers,
            num_kv_heads=num_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
            shuffle_blocks=False,
        )

        # 分配块给一个序列
        num_blocks_per_seq = 3
        block_ids = block_manager.allocate(num_blocks_per_seq)
        assert len(block_ids) == num_blocks_per_seq

        # 创建 block_tables
        block_tables = torch.tensor([block_ids], dtype=torch.int32, device=device)

        # 测试参数
        layer_idx = 0
        num_tokens = 10  # prefill 10 个 tokens
        context_len = 0  # 没有历史

        # 创建测试数据
        query = torch.randn(num_tokens, num_heads, head_dim, device=device, dtype=dtype)
        key = torch.randn(num_tokens, num_heads, head_dim, device=device, dtype=dtype)
        value = torch.randn(num_tokens, num_heads, head_dim, device=device, dtype=dtype)

        # 创建 cu_seqlens
        cu_seqlens = torch.tensor([0, num_tokens], dtype=torch.int32, device=device)
        context_lens = torch.tensor([context_len], dtype=torch.int32, device=device)

        # 获取该层的 KV cache
        key_cache, value_cache = block_manager.get_physical_kv_cache(layer_idx)

        scale = 1.0 / (head_dim**0.5)
        num_kv_groups = 1  # MHA

        # 使用 Triton kernel 计算并写入 cache
        output_triton = paged_attention_triton(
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
            num_kv_groups=num_kv_groups,
        )

        # 验证输出形状
        assert output_triton.shape == (num_tokens, num_heads, head_dim)

        # 使用 naive 实现验证
        key_cache_naive = torch.zeros_like(key_cache)
        value_cache_naive = torch.zeros_like(value_cache)

        output_naive = paged_attention_naive(
            query=query,
            key=key,
            value=value,
            key_cache=key_cache_naive,
            value_cache=value_cache_naive,
            block_tables=block_tables,
            context_lens=context_lens,
            cu_seqlens=cu_seqlens,
            block_size=block_size,
            scale=scale,
            num_kv_groups=num_kv_groups,
        )

        # 验证输出接近
        torch.testing.assert_close(output_triton, output_naive, rtol=1e-2, atol=1e-2)

        # 验证 KV cache 被正确写入
        # 检查 cache 不全为 0
        assert not torch.all(key_cache == 0), "Key cache should be written"
        assert not torch.all(value_cache == 0), "Value cache should be written"

        print("✓ Block allocation and Triton write test passed")

    def test_block_reuse_across_layers(self):
        """测试跨层使用相同的物理块"""
        block_size = 16
        num_blocks = 10
        num_layers = 4
        num_heads = 8
        head_dim = 64
        device = torch.device("cuda")
        dtype = torch.float16

        block_manager = BlockManager(
            block_size=block_size,
            num_blocks=num_blocks,
            num_layers=num_layers,
            num_kv_heads=num_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
            shuffle_blocks=False,
        )

        # 分配块
        block_ids = block_manager.allocate(2)
        block_tables = torch.tensor([block_ids], dtype=torch.int32, device=device)

        # 为每一层写入不同的数据
        num_tokens = 5
        context_lens = torch.tensor([0], dtype=torch.int32, device=device)
        cu_seqlens = torch.tensor([0, num_tokens], dtype=torch.int32, device=device)
        scale = 1.0 / (head_dim**0.5)

        outputs = []
        for layer_idx in range(num_layers):
            # 每层使用不同的随机数据
            torch.manual_seed(layer_idx)
            query = torch.randn(num_tokens, num_heads, head_dim, device=device, dtype=dtype)
            key = torch.randn(num_tokens, num_heads, head_dim, device=device, dtype=dtype)
            value = torch.randn(num_tokens, num_heads, head_dim, device=device, dtype=dtype)

            key_cache, value_cache = block_manager.get_physical_kv_cache(layer_idx)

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
            outputs.append(output)

        # 验证不同层的输出不同（因为输入不同）
        for i in range(num_layers - 1):
            assert not torch.allclose(outputs[i], outputs[i + 1]), (
                f"Layer {i} and {i + 1} should differ"
            )

        print("✓ Block reuse across layers test passed")

    def test_block_free_and_reallocate(self):
        """测试块释放和重新分配"""
        block_size = 16
        num_blocks = 10
        num_layers = 2
        num_heads = 4
        head_dim = 64
        device = torch.device("cuda")
        dtype = torch.float16

        block_manager = BlockManager(
            block_size=block_size,
            num_blocks=num_blocks,
            num_layers=num_layers,
            num_kv_heads=num_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
            shuffle_blocks=False,
        )

        # 第一次分配
        blocks_1 = block_manager.allocate(3)
        assert block_manager.get_num_free_blocks() == 7

        # 写入一些数据到这些块
        layer_idx = 0
        key_cache, value_cache = block_manager.get_physical_kv_cache(layer_idx)

        # 标记第一个块
        for block_id in blocks_1:
            key_cache[block_id, 0, 0, 0] = 999.0

        # 验证写入成功
        for block_id in blocks_1:
            assert key_cache[block_id, 0, 0, 0] == 999.0

        # 释放这些块
        block_manager.free(blocks_1)
        assert block_manager.get_num_free_blocks() == 10

        # 重新分配
        blocks_2 = block_manager.allocate(2)
        assert len(blocks_2) == 2

        # 验证新分配的块可能来自之前释放的块（取决于实现）
        # 但数据应该被清零（如果 BlockManager 有清零逻辑）
        # 注意：当前实现的 BlockManager.free() 并不清零数据
        # 所以这里只验证能够重新使用

        print("✓ Block free and reallocate test passed")


class TestKVCacheLifecycle:
    """测试完整的 KV Cache 生命周期"""

    def test_prefill_then_decode(self):
        """测试 prefill 后接 decode 的场景"""
        block_size = 16
        num_blocks = 20
        num_layers = 1
        num_heads = 8
        head_dim = 128
        device = torch.device("cuda")
        dtype = torch.float16

        block_manager = BlockManager(
            block_size=block_size,
            num_blocks=num_blocks,
            num_layers=num_layers,
            num_kv_heads=num_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
            shuffle_blocks=False,
        )

        layer_idx = 0
        scale = 1.0 / (head_dim**0.5)

        # === Phase 1: Prefill ===
        prefill_len = 10
        blocks_needed = (prefill_len + block_size - 1) // block_size
        block_ids = block_manager.allocate(blocks_needed)
        block_tables = torch.tensor(
            [block_ids + [0] * (4 - len(block_ids))], dtype=torch.int32, device=device
        )

        # Prefill 数据
        query_prefill = torch.randn(prefill_len, num_heads, head_dim, device=device, dtype=dtype)
        key_prefill = torch.randn(prefill_len, num_heads, head_dim, device=device, dtype=dtype)
        value_prefill = torch.randn(prefill_len, num_heads, head_dim, device=device, dtype=dtype)

        context_lens_prefill = torch.tensor([0], dtype=torch.int32, device=device)
        cu_seqlens_prefill = torch.tensor([0, prefill_len], dtype=torch.int32, device=device)

        key_cache, value_cache = block_manager.get_physical_kv_cache(layer_idx)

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

        # === Phase 2: Decode (第一个 token) ===
        query_decode1 = torch.randn(1, num_heads, head_dim, device=device, dtype=dtype)
        key_decode1 = torch.randn(1, num_heads, head_dim, device=device, dtype=dtype)
        value_decode1 = torch.randn(1, num_heads, head_dim, device=device, dtype=dtype)

        context_lens_decode1 = torch.tensor([prefill_len], dtype=torch.int32, device=device)
        cu_seqlens_decode1 = torch.tensor([0, 1], dtype=torch.int32, device=device)

        output_decode1 = paged_attention_triton(
            query=query_decode1,
            key=key_decode1,
            value=value_decode1,
            key_cache=key_cache,
            value_cache=value_cache,
            block_tables=block_tables,
            context_lens=context_lens_decode1,
            cu_seqlens=cu_seqlens_decode1,
            block_size=block_size,
            scale=scale,
            num_kv_groups=1,
        )

        assert output_decode1.shape == (1, num_heads, head_dim)

        # === Phase 3: Decode (第二个 token) ===
        query_decode2 = torch.randn(1, num_heads, head_dim, device=device, dtype=dtype)
        key_decode2 = torch.randn(1, num_heads, head_dim, device=device, dtype=dtype)
        value_decode2 = torch.randn(1, num_heads, head_dim, device=device, dtype=dtype)

        context_lens_decode2 = torch.tensor([prefill_len + 1], dtype=torch.int32, device=device)
        cu_seqlens_decode2 = torch.tensor([0, 1], dtype=torch.int32, device=device)

        output_decode2 = paged_attention_triton(
            query=query_decode2,
            key=key_decode2,
            value=value_decode2,
            key_cache=key_cache,
            value_cache=value_cache,
            block_tables=block_tables,
            context_lens=context_lens_decode2,
            cu_seqlens=cu_seqlens_decode2,
            block_size=block_size,
            scale=scale,
            num_kv_groups=1,
        )

        assert output_decode2.shape == (1, num_heads, head_dim)

        # 验证三个阶段的输出都不是 NaN
        assert not torch.isnan(output_prefill).any()
        assert not torch.isnan(output_decode1).any()
        assert not torch.isnan(output_decode2).any()

        print("✓ Prefill then decode test passed")

    def test_multi_sequence_lifecycle(self):
        """测试多序列的 KV cache 生命周期"""
        block_size = 16
        num_blocks = 30
        num_layers = 1
        num_heads = 8
        head_dim = 64
        device = torch.device("cuda")
        dtype = torch.float16

        block_manager = BlockManager(
            block_size=block_size,
            num_blocks=num_blocks,
            num_layers=num_layers,
            num_kv_heads=num_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
            shuffle_blocks=False,
        )

        layer_idx = 0
        scale = 1.0 / (head_dim**0.5)

        # 创建 3 个序列
        seq_lens = [8, 12, 6]
        batch_size = len(seq_lens)
        total_tokens = sum(seq_lens)

        # 为每个序列分配块
        block_allocations = []
        for seq_len in seq_lens:
            blocks_needed = (seq_len + block_size - 1) // block_size
            blocks = block_manager.allocate(blocks_needed)
            block_allocations.append(blocks)

        # 构造 block_tables（填充到相同长度）
        max_blocks = max(len(b) for b in block_allocations)
        block_tables_list = []
        for blocks in block_allocations:
            padded = blocks + [0] * (max_blocks - len(blocks))
            block_tables_list.append(padded)

        block_tables = torch.tensor(block_tables_list, dtype=torch.int32, device=device)

        # 创建测试数据
        query = torch.randn(total_tokens, num_heads, head_dim, device=device, dtype=dtype)
        key = torch.randn(total_tokens, num_heads, head_dim, device=device, dtype=dtype)
        value = torch.randn(total_tokens, num_heads, head_dim, device=device, dtype=dtype)

        # 构造 cu_seqlens
        cu_seqlens = torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
        for i, seq_len in enumerate(seq_lens):
            cu_seqlens[i + 1] = cu_seqlens[i] + seq_len

        context_lens = torch.zeros(batch_size, dtype=torch.int32, device=device)

        key_cache, value_cache = block_manager.get_physical_kv_cache(layer_idx)

        # 运行 prefill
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

        # 释放第一个序列的块
        block_manager.free(block_allocations[0])

        # 验证可以分配新块
        new_blocks = block_manager.allocate(1)
        assert len(new_blocks) == 1

        print("✓ Multi-sequence lifecycle test passed")


class TestMultiRoundDialogue:
    """测试多轮对话场景"""

    def test_conversation_with_context_growth(self):
        """测试上下文逐渐增长的对话场景"""
        block_size = 16
        num_blocks = 50
        num_layers = 2
        num_heads = 8
        head_dim = 128
        device = torch.device("cuda")
        dtype = torch.float16

        block_manager = BlockManager(
            block_size=block_size,
            num_blocks=num_blocks,
            num_layers=num_layers,
            num_kv_heads=num_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
            shuffle_blocks=False,
        )

        scale = 1.0 / (head_dim**0.5)

        # 模拟 5 轮对话
        current_context_len = 0
        block_ids = []
        max_blocks = 10

        for round_idx in range(5):
            # 每轮添加一些新 token
            new_tokens = (
                8 if round_idx == 0 else 3
            )  # 第一轮更长（用户输入），后续轮较短（模型回复）

            # 检查是否需要分配新块
            total_len = current_context_len + new_tokens
            blocks_needed = (total_len + block_size - 1) // block_size
            if blocks_needed > len(block_ids):
                new_blocks = block_manager.allocate(blocks_needed - len(block_ids))
                block_ids.extend(new_blocks)

            # 构造 block_tables
            block_tables = torch.tensor(
                [block_ids + [0] * (max_blocks - len(block_ids))],
                dtype=torch.int32,
                device=device,
            )

            # 为每一层运行 attention
            for layer_idx in range(num_layers):
                query = torch.randn(new_tokens, num_heads, head_dim, device=device, dtype=dtype)
                key = torch.randn(new_tokens, num_heads, head_dim, device=device, dtype=dtype)
                value = torch.randn(new_tokens, num_heads, head_dim, device=device, dtype=dtype)

                context_lens = torch.tensor([current_context_len], dtype=torch.int32, device=device)
                cu_seqlens = torch.tensor([0, new_tokens], dtype=torch.int32, device=device)

                key_cache, value_cache = block_manager.get_physical_kv_cache(layer_idx)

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

                assert output.shape == (new_tokens, num_heads, head_dim)
                assert not torch.isnan(output).any()

            # 更新上下文长度
            current_context_len += new_tokens

        # 验证最终状态
        assert current_context_len == 8 + 3 * 4  # 第一轮8，后面4轮各3
        assert len(block_ids) == (current_context_len + block_size - 1) // block_size

        print(f"✓ Conversation test passed (final context length: {current_context_len})")


class TestAccuracyComparison:
    """测试与 naive 实现的精度对比"""

    @pytest.mark.parametrize("num_heads,head_dim", [(8, 128), (16, 64), (32, 128)])
    def test_triton_vs_naive_various_configs(self, num_heads, head_dim):
        """测试不同配置下 Triton 与 naive 实现的一致性"""
        block_size = 16
        num_blocks = 20
        num_layers = 1
        device = torch.device("cuda")
        dtype = torch.float16

        block_manager = BlockManager(
            block_size=block_size,
            num_blocks=num_blocks,
            num_layers=num_layers,
            num_kv_heads=num_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
            shuffle_blocks=False,
        )

        layer_idx = 0
        num_tokens = 12
        context_len = 0

        # 分配块
        blocks_needed = (num_tokens + block_size - 1) // block_size
        block_ids = block_manager.allocate(blocks_needed)
        block_tables = torch.tensor(
            [block_ids + [0] * (4 - len(block_ids))], dtype=torch.int32, device=device
        )

        # 创建测试数据
        torch.manual_seed(42)
        query = torch.randn(num_tokens, num_heads, head_dim, device=device, dtype=dtype)
        key = torch.randn(num_tokens, num_heads, head_dim, device=device, dtype=dtype)
        value = torch.randn(num_tokens, num_heads, head_dim, device=device, dtype=dtype)

        context_lens = torch.tensor([context_len], dtype=torch.int32, device=device)
        cu_seqlens = torch.tensor([0, num_tokens], dtype=torch.int32, device=device)

        scale = 1.0 / (head_dim**0.5)

        # Triton 实现
        key_cache_triton, value_cache_triton = block_manager.get_physical_kv_cache(layer_idx)
        output_triton = paged_attention_triton(
            query=query,
            key=key,
            value=value,
            key_cache=key_cache_triton,
            value_cache=value_cache_triton,
            block_tables=block_tables,
            context_lens=context_lens,
            cu_seqlens=cu_seqlens,
            block_size=block_size,
            scale=scale,
            num_kv_groups=1,
        )

        # Naive 实现
        key_cache_naive = torch.zeros_like(key_cache_triton)
        value_cache_naive = torch.zeros_like(value_cache_triton)
        output_naive = paged_attention_naive(
            query=query,
            key=key,
            value=value,
            key_cache=key_cache_naive,
            value_cache=value_cache_naive,
            block_tables=block_tables,
            context_lens=context_lens,
            cu_seqlens=cu_seqlens,
            block_size=block_size,
            scale=scale,
            num_kv_groups=1,
        )

        # 验证输出
        torch.testing.assert_close(output_triton, output_naive, rtol=1e-2, atol=1e-2)

        print(f"✓ Triton vs naive test passed (num_heads={num_heads}, head_dim={head_dim})")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
