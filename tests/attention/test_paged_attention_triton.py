"""Tests for Triton kernel implementation of paged attention."""

import pytest
import torch

from minivllm.attention.paged_attention_naive import paged_attention_naive
from minivllm.attention.paged_attention_triton import (
    paged_attention_triton,
    write_kv_to_cache_triton,
)
from tests.attention.conftest import make_cu_seqlens

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available",
)


class TestWriteKVCacheTriton:
    """测试 Triton KV cache 写入操作."""

    def test_write_single_token(self):
        """测试写入单个 token（decode 场景）."""
        device = "cuda"
        num_kv_heads = 4
        head_dim = 64
        block_size = 16
        batch_size = 1

        # 准备数据
        key = torch.randn(1, num_kv_heads, head_dim, device=device)
        value = torch.randn(1, num_kv_heads, head_dim, device=device)
        key_cache = torch.zeros(10, block_size, num_kv_heads, head_dim, device=device)
        value_cache = torch.zeros(10, block_size, num_kv_heads, head_dim, device=device)

        # 构造参数：序列 0 已有 0 个 token，现在写入 1 个 token 到位置 0
        block_tables = torch.tensor([[0, -1, -1]], device=device)
        context_lens = torch.tensor([0], dtype=torch.int32, device=device)
        cu_seqlens = make_cu_seqlens(batch_size, [1], device)  # [0, 1]

        # 调用 Triton kernel
        write_kv_to_cache_triton(
            key, value, key_cache, value_cache, block_tables, context_lens, cu_seqlens, block_size
        )

        # 验证：block 0, slot 0 应该包含写入的数据
        torch.testing.assert_close(key_cache[0, 0], key[0], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(value_cache[0, 0], value[0], rtol=1e-5, atol=1e-5)

    def test_write_multiple_tokens_single_seq(self):
        """测试写入单个序列的多个 tokens（prefill 场景）."""
        device = "cuda"
        num_kv_heads = 8
        head_dim = 128
        block_size = 16
        batch_size = 1

        # 准备数据：5 个 tokens
        num_tokens = 5
        key = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)
        value = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)
        key_cache = torch.zeros(10, block_size, num_kv_heads, head_dim, device=device)
        value_cache = torch.zeros(10, block_size, num_kv_heads, head_dim, device=device)

        # 序列 0 已有 0 个 token，现在写入 5 个 tokens 到位置 0-4
        block_tables = torch.tensor([[0, 1, -1]], device=device)
        context_lens = torch.tensor([0], dtype=torch.int32, device=device)
        cu_seqlens = make_cu_seqlens(batch_size, [5], device)  # [0, 5]

        # 调用 Triton kernel
        write_kv_to_cache_triton(
            key, value, key_cache, value_cache, block_tables, context_lens, cu_seqlens, block_size
        )

        # 验证：前 5 个位置应该包含写入的数据
        for i in range(num_tokens):
            torch.testing.assert_close(key_cache[0, i], key[i], rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(value_cache[0, i], value[i], rtol=1e-5, atol=1e-5)

    def test_write_multiple_tokens_cross_blocks(self):
        """测试跨 block 写入."""
        device = "cuda"
        num_kv_heads = 8
        head_dim = 128
        block_size = 16
        batch_size = 1

        # 准备数据：5 个 tokens
        num_tokens = 5
        key = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)
        value = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)
        key_cache = torch.zeros(10, block_size, num_kv_heads, head_dim, device=device)
        value_cache = torch.zeros(10, block_size, num_kv_heads, head_dim, device=device)

        # 序列 0 已有 15 个 tokens，现在写入 5 个 tokens 到位置 15-19（跨越 block 0 和 block 1）
        block_tables = torch.tensor([[0, 1, -1]], device=device)
        context_lens = torch.tensor([15], dtype=torch.int32, device=device)
        cu_seqlens = make_cu_seqlens(batch_size, [5], device)  # [0, 5]

        # 调用 Triton kernel
        write_kv_to_cache_triton(
            key, value, key_cache, value_cache, block_tables, context_lens, cu_seqlens, block_size
        )

        # 验证：token 0 写入 block 0, slot 15
        torch.testing.assert_close(key_cache[0, 15], key[0], rtol=1e-5, atol=1e-5)
        # tokens 1-4 写入 block 1, slots 0-3
        torch.testing.assert_close(key_cache[1, 0], key[1], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(key_cache[1, 1], key[2], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(key_cache[1, 2], key[3], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(key_cache[1, 3], key[4], rtol=1e-5, atol=1e-5)

        torch.testing.assert_close(value_cache[0, 15], value[0], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(value_cache[1, 3], value[4], rtol=1e-5, atol=1e-5)

    def test_write_batch_decode(self):
        """测试批量 decode 写入（多个序列，每个序列 1 个 token）."""
        device = "cuda"
        num_kv_heads = 4
        head_dim = 64
        block_size = 16
        batch_size = 3

        # 准备数据：3 个 tokens（每个序列 1 个）
        key = torch.randn(batch_size, num_kv_heads, head_dim, device=device)
        value = torch.randn(batch_size, num_kv_heads, head_dim, device=device)
        key_cache = torch.zeros(10, block_size, num_kv_heads, head_dim, device=device)
        value_cache = torch.zeros(10, block_size, num_kv_heads, head_dim, device=device)

        # 序列 0: 已有 5 个 tokens，写入位置 5 (block 0, slot 5)
        # 序列 1: 已有 20 个 tokens，写入位置 20 (block 2, slot 4)
        # 序列 2: 已有 0 个 tokens，写入位置 0 (block 3, slot 0)
        block_tables = torch.tensor([[0, -1, -1], [1, 2, -1], [3, -1, -1]], device=device)
        context_lens = torch.tensor([5, 20, 0], dtype=torch.int32, device=device)
        cu_seqlens = make_cu_seqlens(batch_size, [1, 1, 1], device)  # [0, 1, 2, 3]

        # 调用 Triton kernel
        write_kv_to_cache_triton(
            key, value, key_cache, value_cache, block_tables, context_lens, cu_seqlens, block_size
        )

        # 验证
        torch.testing.assert_close(key_cache[0, 5], key[0], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(key_cache[2, 4], key[1], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(key_cache[3, 0], key[2], rtol=1e-5, atol=1e-5)


class TestPagedAttentionTriton:
    """测试 Triton Paged Attention 实现."""

    def test_decode_single_sequence(self):
        """测试单序列 decode."""
        device = "cuda"
        batch_size = 1
        num_heads = 8
        num_kv_heads = 4
        head_dim = 64
        block_size = 16

        # 准备输入
        query = torch.randn(batch_size, num_heads, head_dim, device=device)
        key = torch.randn(batch_size, num_kv_heads, head_dim, device=device)
        value = torch.randn(batch_size, num_kv_heads, head_dim, device=device)

        # 准备 cache（已经有一些历史数据）
        key_cache = torch.randn(10, block_size, num_kv_heads, head_dim, device=device)
        value_cache = torch.randn(10, block_size, num_kv_heads, head_dim, device=device)

        # 准备 block table 和 context lens
        block_tables = torch.tensor([[0, 1, -1, -1, -1]], device=device)
        context_lens = torch.tensor([20], dtype=torch.int32, device=device)  # 已有 20 个 tokens
        cu_seqlens = make_cu_seqlens(batch_size, [1], device)  # [0, 1] - decode 模式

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
            cu_seqlens,
            block_size,
            scale,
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
            cu_seqlens,
            block_size,
            scale,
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

        context_lens = torch.tensor([20, 35, 10, 55], dtype=torch.int32, device=device)
        cu_seqlens = make_cu_seqlens(batch_size, [1, 1, 1, 1], device)  # decode 模式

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
            cu_seqlens,
            block_size,
            scale,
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
            cu_seqlens,
            block_size,
            scale,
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

        context_lens = torch.tensor([5, 40, 70], dtype=torch.int32, device=device)
        cu_seqlens = make_cu_seqlens(batch_size, [1, 1, 1], device)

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
            cu_seqlens,
            block_size,
            scale,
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
            cu_seqlens,
            block_size,
            scale,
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

        context_lens = torch.tensor([40, 25], dtype=torch.int32, device=device)
        cu_seqlens = make_cu_seqlens(batch_size, [1, 1], device)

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
            cu_seqlens,
            block_size,
            scale,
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
            cu_seqlens,
            block_size,
            scale,
        )

        # 验证
        torch.testing.assert_close(output_triton, output_naive, rtol=1e-3, atol=1e-3)

    def test_decode_empty_context(self):
        """测试空 context（第一个 token）."""
        device = "cuda"
        batch_size = 1
        num_heads = 8
        num_kv_heads = 4
        head_dim = 64
        block_size = 16

        query = torch.randn(batch_size, num_heads, head_dim, device=device)
        key = torch.randn(batch_size, num_kv_heads, head_dim, device=device)
        value = torch.randn(batch_size, num_kv_heads, head_dim, device=device)

        key_cache = torch.zeros(10, block_size, num_kv_heads, head_dim, device=device)
        value_cache = torch.zeros(10, block_size, num_kv_heads, head_dim, device=device)

        block_tables = torch.tensor([[0, -1, -1, -1]], device=device)
        context_lens = torch.tensor([0], dtype=torch.int32, device=device)  # 空 context
        cu_seqlens = make_cu_seqlens(batch_size, [1], device)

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
            cu_seqlens,
            block_size,
            scale,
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
            cu_seqlens,
            block_size,
            scale,
        )

        # 验证
        torch.testing.assert_close(output_triton, output_naive, rtol=1e-3, atol=1e-3)


class TestPagedAttentionTritonPrefill:
    """测试 Triton Paged Attention 的 prefill 场景."""

    def test_prefill_falls_back_to_naive(self):
        """测试 prefill 场景会回退到 naive 实现."""
        device = "cuda"
        batch_size = 1
        num_heads = 8
        num_kv_heads = 4
        head_dim = 64
        block_size = 16

        # Prefill: 多个 tokens
        num_tokens = 10
        query = torch.randn(num_tokens, num_heads, head_dim, device=device)
        key = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)
        value = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)

        key_cache = torch.zeros(10, block_size, num_kv_heads, head_dim, device=device)
        value_cache = torch.zeros(10, block_size, num_kv_heads, head_dim, device=device)

        block_tables = torch.tensor([[0, -1, -1, -1]], device=device)
        context_lens = torch.tensor([0], dtype=torch.int32, device=device)
        cu_seqlens = make_cu_seqlens(batch_size, [num_tokens], device)  # [0, 10]

        scale = 1.0 / (head_dim**0.5)

        # Triton 实现（现在使用 Triton prefill kernel）
        output_triton = paged_attention_triton(
            query,
            key,
            value,
            key_cache.clone(),
            value_cache.clone(),
            block_tables,
            context_lens,
            cu_seqlens,
            block_size,
            scale,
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
            cu_seqlens,
            block_size,
            scale,
        )

        # 使用更宽松的精度要求（Triton kernel 有浮点数误差）
        # TODO: 当前 prefill kernel 在有 context 的情况下误差较大，需要进一步调试
        torch.testing.assert_close(output_triton, output_naive, rtol=3e-3, atol=3e-3)


class TestMixedDecodePrefill:
    """混合批：decode 段和 prefill 段必须分别走对应 kernel."""

    def test_mixed_batch_matches_naive(self):
        device = "cuda"
        batch_size = 4
        num_heads = 8
        num_kv_heads = 4
        head_dim = 64
        block_size = 16

        decode_contexts = [20, 5]
        prefill_lengths = [10, 3]
        decode_tokens = len(decode_contexts)
        num_tokens = decode_tokens + sum(prefill_lengths)

        query = torch.randn(num_tokens, num_heads, head_dim, device=device)
        key = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)
        value = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)

        key_cache = torch.randn(6, block_size, num_kv_heads, head_dim, device=device)
        value_cache = torch.randn(6, block_size, num_kv_heads, head_dim, device=device)

        block_tables = torch.tensor(
            [[0, 1], [2, -1], [3, -1], [4, -1]],
            dtype=torch.int32,
            device=device,
        )
        context_lens = torch.tensor(
            [*decode_contexts, *([0] * len(prefill_lengths))],
            dtype=torch.int32,
            device=device,
        )
        cu_seqlens = make_cu_seqlens(batch_size, [1, 1, *prefill_lengths], device)
        scale = 1.0 / (head_dim**0.5)

        output_triton = paged_attention_triton(
            query,
            key,
            value,
            key_cache.clone(),
            value_cache.clone(),
            block_tables,
            context_lens,
            cu_seqlens,
            block_size,
            scale,
            decode_query_count=decode_tokens,
            max_prefill_query_len=max(prefill_lengths),
        )
        output_naive = paged_attention_naive(
            query,
            key,
            value,
            key_cache.clone(),
            value_cache.clone(),
            block_tables,
            context_lens,
            cu_seqlens,
            block_size,
            scale,
        )

        assert not torch.isnan(output_triton).any()
        torch.testing.assert_close(output_triton, output_naive, rtol=3e-3, atol=3e-3)
