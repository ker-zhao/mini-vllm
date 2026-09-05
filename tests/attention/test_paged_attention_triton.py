"""Tests for Triton kernel implementation of paged attention."""

import pytest
import torch

from minillm.attention.paged_attention import paged_attention_naive

try:
    from minillm.attention.paged_attention_triton import (
        TRITON_AVAILABLE,
        paged_attention_triton,
        write_kv_to_cache_triton,
    )
except ImportError:
    TRITON_AVAILABLE = False

pytestmark = pytest.mark.skipif(
    not TRITON_AVAILABLE or not torch.cuda.is_available(),
    reason="Triton not available or CUDA not available",
)


class TestWriteKVCacheTriton:
    """测试 Triton KV cache 写入操作."""

    def test_write_single_token(self):
        """测试写入单个 token."""
        device = "cuda"
        num_kv_heads = 4
        head_dim = 64
        block_size = 16

        # 准备数据
        key = torch.randn(1, num_kv_heads, head_dim, device=device)
        value = torch.randn(1, num_kv_heads, head_dim, device=device)
        key_cache = torch.zeros(10, block_size, num_kv_heads, head_dim, device=device)
        value_cache = torch.zeros(10, block_size, num_kv_heads, head_dim, device=device)
        slot_mapping = torch.tensor([0], device=device)

        # 调用 Triton kernel
        write_kv_to_cache_triton(key, value, key_cache, value_cache, slot_mapping, block_size)

        # 验证：block 0, slot 0 应该包含写入的数据
        torch.testing.assert_close(key_cache[0, 0], key[0], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(value_cache[0, 0], value[0], rtol=1e-5, atol=1e-5)

    def test_write_multiple_tokens(self):
        """测试写入多个 tokens."""
        device = "cuda"
        num_kv_heads = 8
        head_dim = 128
        block_size = 16

        # 准备数据
        num_tokens = 5
        key = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)
        value = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)
        key_cache = torch.zeros(10, block_size, num_kv_heads, head_dim, device=device)
        value_cache = torch.zeros(10, block_size, num_kv_heads, head_dim, device=device)
        slot_mapping = torch.tensor([0, 1, 2, 16, 17], device=device)  # 跨越两个 blocks

        # 调用 Triton kernel
        write_kv_to_cache_triton(key, value, key_cache, value_cache, slot_mapping, block_size)

        # 验证
        torch.testing.assert_close(key_cache[0, 0], key[0], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(key_cache[0, 1], key[1], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(key_cache[0, 2], key[2], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(key_cache[1, 0], key[3], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(key_cache[1, 1], key[4], rtol=1e-5, atol=1e-5)

        torch.testing.assert_close(value_cache[0, 0], value[0], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(value_cache[1, 1], value[4], rtol=1e-5, atol=1e-5)


class TestPagedAttentionTriton:
    """测试 Triton Paged Attention 实现."""

    def test_decode_single_sequence(self):
        """测试单序列 decode."""
        device = "cuda"
        num_heads = 8
        num_kv_heads = 4
        head_dim = 64
        block_size = 16
        num_kv_groups = num_heads // num_kv_heads

        # 准备输入
        query = torch.randn(1, num_heads, head_dim, device=device)
        key = torch.randn(1, num_kv_heads, head_dim, device=device)
        value = torch.randn(1, num_kv_heads, head_dim, device=device)

        # 准备 cache（已经有一些历史数据）
        key_cache = torch.randn(10, block_size, num_kv_heads, head_dim, device=device)
        value_cache = torch.randn(10, block_size, num_kv_heads, head_dim, device=device)

        # 准备 block table 和 context lens
        block_tables = torch.tensor([[0, 1, -1, -1, -1]], device=device)
        context_lens = torch.tensor([20], device=device)  # 已有 20 个 tokens
        slot_mapping = torch.tensor([20], device=device)  # 新 token 写入 slot 20

        scale = 1.0 / (head_dim**0.5)

        # Triton 实现
        output_triton = paged_attention_triton(
            query,
            key,
            value,
            key_cache.clone(),
            value_cache.clone(),
            block_tables,
            context_lens,
            slot_mapping,
            block_size,
            scale,
            num_kv_groups,
        )

        # Naive 实现（作为参考）
        output_naive = paged_attention_naive(
            query,
            key,
            value,
            key_cache.clone(),
            value_cache.clone(),
            block_tables,
            context_lens,
            slot_mapping,
            block_size,
            scale,
            num_kv_groups,
        )

        # 验证数值一致性
        torch.testing.assert_close(output_triton, output_naive, rtol=1e-3, atol=1e-3)

    def test_decode_batch(self):
        """测试批量 decode."""
        device = "cuda"
        batch_size = 4
        num_heads = 8
        num_kv_heads = 4
        head_dim = 64
        block_size = 16
        num_kv_groups = num_heads // num_kv_heads

        # 准备输入（batch_size 个 tokens）
        query = torch.randn(batch_size, num_heads, head_dim, device=device)
        key = torch.randn(batch_size, num_kv_heads, head_dim, device=device)
        value = torch.randn(batch_size, num_kv_heads, head_dim, device=device)

        # 准备 cache
        key_cache = torch.randn(20, block_size, num_kv_heads, head_dim, device=device)
        value_cache = torch.randn(20, block_size, num_kv_heads, head_dim, device=device)

        # 每个序列使用不同的 blocks
        block_tables = torch.tensor(
            [
                [0, 1, -1, -1],
                [2, 3, 4, -1],
                [5, -1, -1, -1],
                [6, 7, 8, 9],
            ],
            device=device,
        )

        context_lens = torch.tensor([20, 35, 10, 55], device=device)
        slot_mapping = torch.tensor([20, 35, 10, 55], device=device)

        scale = 1.0 / (head_dim**0.5)

        # Triton 实现
        output_triton = paged_attention_triton(
            query,
            key,
            value,
            key_cache.clone(),
            value_cache.clone(),
            block_tables,
            context_lens,
            slot_mapping,
            block_size,
            scale,
            num_kv_groups,
        )

        # Naive 实现
        output_naive = paged_attention_naive(
            query,
            key,
            value,
            key_cache.clone(),
            value_cache.clone(),
            block_tables,
            context_lens,
            slot_mapping,
            block_size,
            scale,
            num_kv_groups,
        )

        # 验证数值一致性
        torch.testing.assert_close(output_triton, output_naive, rtol=1e-3, atol=1e-3)

    def test_decode_different_context_lengths(self):
        """测试不同的 context lengths."""
        device = "cuda"
        batch_size = 3
        num_heads = 8
        num_kv_heads = 8  # MHA
        head_dim = 128
        block_size = 16
        num_kv_groups = 1

        query = torch.randn(batch_size, num_heads, head_dim, device=device)
        key = torch.randn(batch_size, num_kv_heads, head_dim, device=device)
        value = torch.randn(batch_size, num_kv_heads, head_dim, device=device)

        key_cache = torch.randn(30, block_size, num_kv_heads, head_dim, device=device)
        value_cache = torch.randn(30, block_size, num_kv_heads, head_dim, device=device)

        # 不同长度的序列
        block_tables = torch.tensor(
            [
                [0, -1, -1, -1, -1],
                [1, 2, 3, -1, -1],
                [4, 5, 6, 7, 8],
            ],
            device=device,
        )

        context_lens = torch.tensor([5, 40, 70], device=device)
        slot_mapping = torch.tensor([5, 40, 70], device=device)

        scale = 1.0 / (head_dim**0.5)

        # Triton 实现
        output_triton = paged_attention_triton(
            query,
            key,
            value,
            key_cache.clone(),
            value_cache.clone(),
            block_tables,
            context_lens,
            slot_mapping,
            block_size,
            scale,
            num_kv_groups,
        )

        # Naive 实现
        output_naive = paged_attention_naive(
            query,
            key,
            value,
            key_cache.clone(),
            value_cache.clone(),
            block_tables,
            context_lens,
            slot_mapping,
            block_size,
            scale,
            num_kv_groups,
        )

        # 验证
        torch.testing.assert_close(output_triton, output_naive, rtol=1e-3, atol=1e-3)

    def test_decode_gqa(self):
        """测试 GQA (Grouped Query Attention)."""
        device = "cuda"
        batch_size = 2
        num_heads = 32
        num_kv_heads = 8  # GQA: 32 / 8 = 4 groups
        head_dim = 64
        block_size = 16
        num_kv_groups = num_heads // num_kv_heads

        query = torch.randn(batch_size, num_heads, head_dim, device=device)
        key = torch.randn(batch_size, num_kv_heads, head_dim, device=device)
        value = torch.randn(batch_size, num_kv_heads, head_dim, device=device)

        key_cache = torch.randn(10, block_size, num_kv_heads, head_dim, device=device)
        value_cache = torch.randn(10, block_size, num_kv_heads, head_dim, device=device)

        block_tables = torch.tensor(
            [
                [0, 1, 2, -1],
                [3, 4, -1, -1],
            ],
            device=device,
        )

        context_lens = torch.tensor([40, 25], device=device)
        slot_mapping = torch.tensor([40, 25], device=device)

        scale = 1.0 / (head_dim**0.5)

        # Triton 实现
        output_triton = paged_attention_triton(
            query,
            key,
            value,
            key_cache.clone(),
            value_cache.clone(),
            block_tables,
            context_lens,
            slot_mapping,
            block_size,
            scale,
            num_kv_groups,
        )

        # Naive 实现
        output_naive = paged_attention_naive(
            query,
            key,
            value,
            key_cache.clone(),
            value_cache.clone(),
            block_tables,
            context_lens,
            slot_mapping,
            block_size,
            scale,
            num_kv_groups,
        )

        # 验证
        torch.testing.assert_close(output_triton, output_naive, rtol=1e-3, atol=1e-3)

    def test_decode_empty_context(self):
        """测试空 context（第一个 token）."""
        device = "cuda"
        num_heads = 8
        num_kv_heads = 4
        head_dim = 64
        block_size = 16
        num_kv_groups = num_heads // num_kv_heads

        query = torch.randn(1, num_heads, head_dim, device=device)
        key = torch.randn(1, num_kv_heads, head_dim, device=device)
        value = torch.randn(1, num_kv_heads, head_dim, device=device)

        key_cache = torch.zeros(10, block_size, num_kv_heads, head_dim, device=device)
        value_cache = torch.zeros(10, block_size, num_kv_heads, head_dim, device=device)

        block_tables = torch.tensor([[0, -1, -1, -1]], device=device)
        context_lens = torch.tensor([0], device=device)  # 空 context
        slot_mapping = torch.tensor([0], device=device)

        scale = 1.0 / (head_dim**0.5)

        # Triton 实现
        output_triton = paged_attention_triton(
            query,
            key,
            value,
            key_cache.clone(),
            value_cache.clone(),
            block_tables,
            context_lens,
            slot_mapping,
            block_size,
            scale,
            num_kv_groups,
        )

        # Naive 实现
        output_naive = paged_attention_naive(
            query,
            key,
            value,
            key_cache.clone(),
            value_cache.clone(),
            block_tables,
            context_lens,
            slot_mapping,
            block_size,
            scale,
            num_kv_groups,
        )

        # 验证
        torch.testing.assert_close(output_triton, output_naive, rtol=1e-3, atol=1e-3)


class TestPagedAttentionTritonPrefill:
    """测试 Triton Paged Attention 的 prefill 场景."""

    def test_prefill_falls_back_to_naive(self):
        """测试 prefill 场景会回退到 naive 实现."""
        device = "cuda"
        num_heads = 8
        num_kv_heads = 4
        head_dim = 64
        block_size = 16
        num_kv_groups = num_heads // num_kv_heads

        # Prefill: 多个 tokens
        num_tokens = 10
        query = torch.randn(num_tokens, num_heads, head_dim, device=device)
        key = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)
        value = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)

        key_cache = torch.zeros(10, block_size, num_kv_heads, head_dim, device=device)
        value_cache = torch.zeros(10, block_size, num_kv_heads, head_dim, device=device)

        block_tables = torch.tensor([[0, -1, -1, -1]], device=device)
        context_lens = torch.tensor([0], device=device)
        slot_mapping = torch.arange(num_tokens, device=device)

        scale = 1.0 / (head_dim**0.5)

        # Triton 实现（应该回退到 naive）
        output_triton = paged_attention_triton(
            query,
            key,
            value,
            key_cache.clone(),
            value_cache.clone(),
            block_tables,
            context_lens,
            slot_mapping,
            block_size,
            scale,
            num_kv_groups,
        )

        # Naive 实现
        output_naive = paged_attention_naive(
            query,
            key,
            value,
            key_cache.clone(),
            value_cache.clone(),
            block_tables,
            context_lens,
            slot_mapping,
            block_size,
            scale,
            num_kv_groups,
        )

        # 应该完全一致（因为都是 naive 实现）
        torch.testing.assert_close(output_triton, output_naive, rtol=1e-5, atol=1e-5)
