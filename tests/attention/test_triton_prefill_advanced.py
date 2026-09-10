"""Advanced tests for Triton Paged Attention Prefill Kernel.

测试覆盖：
1. 边界条件：极短/极长序列、跨多个 block
2. 混合场景：batch 内不同长度序列的 prefill
3. Context 场景：有历史 context 的 prefill
4. 数值精度：不同 dtype 和精度要求
5. GQA/MHA：不同的 attention 模式
6. Causal mask：因果注意力的正确性
7. 性能极限：大规模场景
"""

import pytest
import torch

from minillm.attention.paged_attention_naive import paged_attention_naive
from minillm.attention.paged_attention_triton import (
    paged_attention_triton,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available",
)


def make_cu_seqlens(batch_size: int, num_tokens_per_seq: list[int], device) -> torch.Tensor:
    """构造 cu_seqlens tensor."""
    cu_seqlens = torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
    for i in range(batch_size):
        cu_seqlens[i + 1] = cu_seqlens[i] + num_tokens_per_seq[i]
    return cu_seqlens


class TestPrefillBoundaryConditions:
    """测试 Prefill 的边界条件."""

    def test_prefill_single_token(self):
        """测试单 token prefill（边界情况）."""
        device = "cuda"
        batch_size = 1
        num_heads = 8
        num_kv_heads = 4
        head_dim = 64
        block_size = 16
        num_kv_groups = num_heads // num_kv_heads

        # 只有 1 个 token
        num_tokens = 1
        query = torch.randn(num_tokens, num_heads, head_dim, device=device)
        key = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)
        value = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)

        key_cache = torch.zeros(10, block_size, num_kv_heads, head_dim, device=device)
        value_cache = torch.zeros(10, block_size, num_kv_heads, head_dim, device=device)

        block_tables = torch.tensor([[0, -1, -1]], device=device)
        context_lens = torch.tensor([0], dtype=torch.int32, device=device)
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
            cu_seqlens,
            block_size,
            scale,
            num_kv_groups,
        )

        # Triton kernel 的浮点误差略大，使用更宽松的容差
        torch.testing.assert_close(output_triton, output_naive, rtol=5e-3, atol=5e-3)

    def test_prefill_exactly_one_block(self):
        """测试恰好填满一个 block."""
        device = "cuda"
        batch_size = 1
        num_heads = 8
        num_kv_heads = 8
        head_dim = 64
        block_size = 16
        num_kv_groups = 1

        # 恰好 16 个 tokens
        num_tokens = 16
        query = torch.randn(num_tokens, num_heads, head_dim, device=device)
        key = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)
        value = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)

        key_cache = torch.zeros(10, block_size, num_kv_heads, head_dim, device=device)
        value_cache = torch.zeros(10, block_size, num_kv_heads, head_dim, device=device)

        block_tables = torch.tensor([[0, -1, -1]], device=device)
        context_lens = torch.tensor([0], dtype=torch.int32, device=device)
        cu_seqlens = make_cu_seqlens(batch_size, [16], device)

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
            num_kv_groups,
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
            num_kv_groups,
        )

        # Triton kernel 的浮点误差略大，使用更宽松的容差
        torch.testing.assert_close(output_triton, output_naive, rtol=5e-3, atol=5e-3)

    def test_prefill_cross_multiple_blocks(self):
        """测试跨越多个 blocks 的长序列 prefill."""
        device = "cuda"
        batch_size = 1
        num_heads = 8
        num_kv_heads = 4
        head_dim = 64
        block_size = 16
        num_kv_groups = num_heads // num_kv_heads

        # 50 个 tokens，跨越 4 个 blocks
        num_tokens = 50
        query = torch.randn(num_tokens, num_heads, head_dim, device=device)
        key = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)
        value = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)

        key_cache = torch.zeros(10, block_size, num_kv_heads, head_dim, device=device)
        value_cache = torch.zeros(10, block_size, num_kv_heads, head_dim, device=device)

        block_tables = torch.tensor([[0, 1, 2, 3, -1]], device=device)
        context_lens = torch.tensor([0], dtype=torch.int32, device=device)
        cu_seqlens = make_cu_seqlens(batch_size, [50], device)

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
            num_kv_groups,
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
            num_kv_groups,
        )

        # Triton kernel 的浮点误差略大，使用更宽松的容差
        torch.testing.assert_close(output_triton, output_naive, rtol=5e-3, atol=5e-3)

    def test_prefill_very_long_sequence(self):
        """测试非常长的序列（128 tokens）."""
        device = "cuda"
        batch_size = 1
        num_heads = 8
        num_kv_heads = 8
        head_dim = 128
        block_size = 16
        num_kv_groups = 1

        # 128 个 tokens，跨越 8 个 blocks
        num_tokens = 128
        query = torch.randn(num_tokens, num_heads, head_dim, device=device)
        key = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)
        value = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)

        key_cache = torch.zeros(20, block_size, num_kv_heads, head_dim, device=device)
        value_cache = torch.zeros(20, block_size, num_kv_heads, head_dim, device=device)

        block_tables = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, -1, -1]], device=device)
        context_lens = torch.tensor([0], dtype=torch.int32, device=device)
        cu_seqlens = make_cu_seqlens(batch_size, [128], device)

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
            num_kv_groups,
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
            num_kv_groups,
        )

        # Triton kernel 的浮点误差略大，使用更宽松的容差
        torch.testing.assert_close(output_triton, output_naive, rtol=5e-3, atol=5e-3)


class TestPrefillWithContext:
    """测试有历史 context 的 prefill 场景."""

    def test_prefill_with_small_context(self):
        """测试有少量历史 context 的 prefill."""
        device = "cuda"
        batch_size = 1
        num_heads = 8
        num_kv_heads = 4
        head_dim = 64
        block_size = 16
        num_kv_groups = num_heads // num_kv_heads

        # 准备历史数据：已有 5 个 tokens
        key_cache = torch.randn(10, block_size, num_kv_heads, head_dim, device=device)
        value_cache = torch.randn(10, block_size, num_kv_heads, head_dim, device=device)

        # 现在 prefill 10 个新 tokens
        num_tokens = 10
        query = torch.randn(num_tokens, num_heads, head_dim, device=device)
        key = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)
        value = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)

        block_tables = torch.tensor([[0, 1, -1, -1]], device=device)
        context_lens = torch.tensor([5], dtype=torch.int32, device=device)  # 已有 5 个 tokens
        cu_seqlens = make_cu_seqlens(batch_size, [10], device)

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
            num_kv_groups,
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
            num_kv_groups,
        )

        # Triton kernel 的浮点误差略大，使用更宽松的容差
        torch.testing.assert_close(output_triton, output_naive, rtol=5e-3, atol=5e-3)

    def test_prefill_with_large_context(self):
        """测试有大量历史 context 的 prefill."""
        device = "cuda"
        batch_size = 1
        num_heads = 8
        num_kv_heads = 8
        head_dim = 128
        block_size = 16
        num_kv_groups = 1

        # 已有 48 个 tokens（3 个完整的 blocks）
        key_cache = torch.randn(10, block_size, num_kv_heads, head_dim, device=device)
        value_cache = torch.randn(10, block_size, num_kv_heads, head_dim, device=device)

        # 现在 prefill 32 个新 tokens
        num_tokens = 32
        query = torch.randn(num_tokens, num_heads, head_dim, device=device)
        key = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)
        value = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)

        block_tables = torch.tensor([[0, 1, 2, 3, 4, -1]], device=device)
        context_lens = torch.tensor([48], dtype=torch.int32, device=device)
        cu_seqlens = make_cu_seqlens(batch_size, [32], device)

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
            num_kv_groups,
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
            num_kv_groups,
        )

        # Triton kernel 的浮点误差略大，使用更宽松的容差
        torch.testing.assert_close(output_triton, output_naive, rtol=5e-3, atol=5e-3)

    def test_prefill_context_cross_block_boundary(self):
        """测试 context 在 block 边界的情况."""
        device = "cuda"
        batch_size = 1
        num_heads = 8
        num_kv_heads = 4
        head_dim = 64
        block_size = 16
        num_kv_groups = num_heads // num_kv_heads

        # context_len = 15（block 0 未满）
        key_cache = torch.randn(10, block_size, num_kv_heads, head_dim, device=device)
        value_cache = torch.randn(10, block_size, num_kv_heads, head_dim, device=device)

        # prefill 10 个 tokens，会跨越 block 边界
        num_tokens = 10
        query = torch.randn(num_tokens, num_heads, head_dim, device=device)
        key = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)
        value = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)

        block_tables = torch.tensor([[0, 1, -1]], device=device)
        context_lens = torch.tensor([15], dtype=torch.int32, device=device)
        cu_seqlens = make_cu_seqlens(batch_size, [10], device)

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
            num_kv_groups,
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
            num_kv_groups,
        )

        # Triton kernel 的浮点误差略大，使用更宽松的容差
        torch.testing.assert_close(output_triton, output_naive, rtol=5e-3, atol=5e-3)


class TestPrefillBatchMixed:
    """测试 batch 内混合场景."""

    def test_prefill_batch_different_lengths(self):
        """测试 batch 内不同长度的序列."""
        device = "cuda"
        batch_size = 3
        num_heads = 8
        num_kv_heads = 4
        head_dim = 64
        block_size = 16
        num_kv_groups = num_heads // num_kv_heads

        # 3 个序列：5, 20, 10 个 tokens
        seq_lens = [5, 20, 10]
        num_tokens = sum(seq_lens)

        query = torch.randn(num_tokens, num_heads, head_dim, device=device)
        key = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)
        value = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)

        key_cache = torch.zeros(20, block_size, num_kv_heads, head_dim, device=device)
        value_cache = torch.zeros(20, block_size, num_kv_heads, head_dim, device=device)

        block_tables = torch.tensor(
            [
                [0, -1, -1, -1],
                [1, 2, -1, -1],
                [3, -1, -1, -1],
            ],
            device=device,
        )
        context_lens = torch.tensor([0, 0, 0], dtype=torch.int32, device=device)
        cu_seqlens = make_cu_seqlens(batch_size, seq_lens, device)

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
            num_kv_groups,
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
            num_kv_groups,
        )

        # Triton kernel 的浮点误差略大，使用更宽松的容差
        torch.testing.assert_close(output_triton, output_naive, rtol=5e-3, atol=5e-3)

    def test_prefill_batch_with_different_contexts(self):
        """测试 batch 内不同 context 长度."""
        device = "cuda"
        batch_size = 3
        num_heads = 8
        num_kv_heads = 8
        head_dim = 64
        block_size = 16
        num_kv_groups = 1

        # 3 个序列，每个有不同的历史 context
        seq_lens = [10, 15, 8]
        num_tokens = sum(seq_lens)

        query = torch.randn(num_tokens, num_heads, head_dim, device=device)
        key = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)
        value = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)

        key_cache = torch.randn(20, block_size, num_kv_heads, head_dim, device=device)
        value_cache = torch.randn(20, block_size, num_kv_heads, head_dim, device=device)

        block_tables = torch.tensor(
            [
                [0, 1, -1, -1],
                [2, 3, 4, -1],
                [5, 6, -1, -1],
            ],
            device=device,
        )
        # 不同的历史长度：5, 30, 18
        context_lens = torch.tensor([5, 30, 18], dtype=torch.int32, device=device)
        cu_seqlens = make_cu_seqlens(batch_size, seq_lens, device)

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
            num_kv_groups,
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
            num_kv_groups,
        )

        # Triton kernel 的浮点误差略大，使用更宽松的容差
        torch.testing.assert_close(output_triton, output_naive, rtol=5e-3, atol=5e-3)


class TestPrefillGQA:
    """测试不同的 GQA 配置."""

    def test_prefill_gqa_4_groups(self):
        """测试 GQA with 4 groups (32 heads / 8 kv_heads)."""
        device = "cuda"
        batch_size = 1
        num_heads = 32
        num_kv_heads = 8
        head_dim = 64
        block_size = 16
        num_kv_groups = num_heads // num_kv_heads

        num_tokens = 20
        query = torch.randn(num_tokens, num_heads, head_dim, device=device)
        key = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)
        value = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)

        key_cache = torch.zeros(10, block_size, num_kv_heads, head_dim, device=device)
        value_cache = torch.zeros(10, block_size, num_kv_heads, head_dim, device=device)

        block_tables = torch.tensor([[0, 1, -1]], device=device)
        context_lens = torch.tensor([0], dtype=torch.int32, device=device)
        cu_seqlens = make_cu_seqlens(batch_size, [20], device)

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
            num_kv_groups,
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
            num_kv_groups,
        )

        # Triton kernel 的浮点误差略大，使用更宽松的容差
        torch.testing.assert_close(output_triton, output_naive, rtol=5e-3, atol=5e-3)

    def test_prefill_mha(self):
        """测试 MHA (num_heads == num_kv_heads)."""
        device = "cuda"
        batch_size = 1
        num_heads = 16
        num_kv_heads = 16
        head_dim = 128
        block_size = 16
        num_kv_groups = 1

        num_tokens = 30
        query = torch.randn(num_tokens, num_heads, head_dim, device=device)
        key = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)
        value = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)

        key_cache = torch.zeros(10, block_size, num_kv_heads, head_dim, device=device)
        value_cache = torch.zeros(10, block_size, num_kv_heads, head_dim, device=device)

        block_tables = torch.tensor([[0, 1, -1]], device=device)
        context_lens = torch.tensor([0], dtype=torch.int32, device=device)
        cu_seqlens = make_cu_seqlens(batch_size, [30], device)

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
            num_kv_groups,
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
            num_kv_groups,
        )

        # Triton kernel 的浮点误差略大，使用更宽松的容差
        torch.testing.assert_close(output_triton, output_naive, rtol=5e-3, atol=5e-3)


class TestPrefillCausalMask:
    """测试 Causal Mask 的正确性."""

    def test_causal_mask_correctness(self):
        """验证 causal mask 的正确性：每个 query 只能看到之前的 keys."""
        device = "cuda"
        batch_size = 1
        num_heads = 4
        num_kv_heads = 4
        head_dim = 32
        block_size = 16
        num_kv_groups = 1

        num_tokens = 8
        # 使用特殊的数据模式来验证 causal mask
        query = torch.randn(num_tokens, num_heads, head_dim, device=device)
        key = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)
        value = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)

        key_cache = torch.zeros(10, block_size, num_kv_heads, head_dim, device=device)
        value_cache = torch.zeros(10, block_size, num_kv_heads, head_dim, device=device)

        block_tables = torch.tensor([[0, -1]], device=device)
        context_lens = torch.tensor([0], dtype=torch.int32, device=device)
        cu_seqlens = make_cu_seqlens(batch_size, [8], device)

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
            num_kv_groups,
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
            num_kv_groups,
        )

        # Triton kernel 的浮点误差略大，使用更宽松的容差
        torch.testing.assert_close(output_triton, output_naive, rtol=5e-3, atol=5e-3)

    def test_causal_mask_with_context(self):
        """测试有 context 时的 causal mask."""
        device = "cuda"
        batch_size = 1
        num_heads = 8
        num_kv_heads = 8
        head_dim = 64
        block_size = 16
        num_kv_groups = 1

        # 已有 10 个 tokens，现在 prefill 8 个新 tokens
        key_cache = torch.randn(10, block_size, num_kv_heads, head_dim, device=device)
        value_cache = torch.randn(10, block_size, num_kv_heads, head_dim, device=device)

        num_tokens = 8
        query = torch.randn(num_tokens, num_heads, head_dim, device=device)
        key = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)
        value = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)

        block_tables = torch.tensor([[0, 1, -1]], device=device)
        context_lens = torch.tensor([10], dtype=torch.int32, device=device)
        cu_seqlens = make_cu_seqlens(batch_size, [8], device)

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
            num_kv_groups,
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
            num_kv_groups,
        )

        # Triton kernel 的浮点误差略大，使用更宽松的容差
        torch.testing.assert_close(output_triton, output_naive, rtol=5e-3, atol=5e-3)


class TestPrefillDtype:
    """测试不同 dtype 的支持."""

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
    def test_prefill_different_dtypes(self, dtype):
        """测试不同的数据类型."""
        device = "cuda"
        batch_size = 1
        num_heads = 8
        num_kv_heads = 4
        head_dim = 64
        block_size = 16
        num_kv_groups = num_heads // num_kv_heads

        num_tokens = 20
        query = torch.randn(num_tokens, num_heads, head_dim, device=device, dtype=dtype)
        key = torch.randn(num_tokens, num_kv_heads, head_dim, device=device, dtype=dtype)
        value = torch.randn(num_tokens, num_kv_heads, head_dim, device=device, dtype=dtype)

        key_cache = torch.zeros(10, block_size, num_kv_heads, head_dim, device=device, dtype=dtype)
        value_cache = torch.zeros(
            10, block_size, num_kv_heads, head_dim, device=device, dtype=dtype
        )

        block_tables = torch.tensor([[0, 1, -1]], device=device)
        context_lens = torch.tensor([0], dtype=torch.int32, device=device)
        cu_seqlens = make_cu_seqlens(batch_size, [20], device)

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
            num_kv_groups,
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
            num_kv_groups,
        )

        # float16 需要更宽松的精度
        if dtype == torch.float16:
            torch.testing.assert_close(output_triton, output_naive, rtol=1e-2, atol=1e-2)
        else:
            torch.testing.assert_close(output_triton, output_naive, rtol=5e-3, atol=5e-3)


class TestPrefillStressTest:
    """压力测试."""

    def test_large_batch_prefill(self):
        """测试大 batch 的 prefill."""
        device = "cuda"
        batch_size = 8
        num_heads = 8
        num_kv_heads = 4
        head_dim = 64
        block_size = 16
        num_kv_groups = num_heads // num_kv_heads

        # 8 个序列，每个 15-25 个 tokens
        seq_lens = [15, 20, 18, 22, 16, 25, 19, 17]
        num_tokens = sum(seq_lens)

        query = torch.randn(num_tokens, num_heads, head_dim, device=device)
        key = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)
        value = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)

        key_cache = torch.zeros(50, block_size, num_kv_heads, head_dim, device=device)
        value_cache = torch.zeros(50, block_size, num_kv_heads, head_dim, device=device)

        block_tables = torch.tensor(
            [
                [0, -1, -1, -1],
                [1, 2, -1, -1],
                [3, 4, -1, -1],
                [5, 6, -1, -1],
                [7, -1, -1, -1],
                [8, 9, -1, -1],
                [10, 11, -1, -1],
                [12, 13, -1, -1],
            ],
            device=device,
        )
        context_lens = torch.zeros(batch_size, dtype=torch.int32, device=device)
        cu_seqlens = make_cu_seqlens(batch_size, seq_lens, device)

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
            num_kv_groups,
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
            num_kv_groups,
        )

        # Triton kernel 的浮点误差略大，使用更宽松的容差
        torch.testing.assert_close(output_triton, output_naive, rtol=5e-3, atol=5e-3)

    def test_mixed_short_and_long_sequences(self):
        """测试混合的短序列和长序列."""
        device = "cuda"
        batch_size = 4
        num_heads = 8
        num_kv_heads = 8
        head_dim = 128
        block_size = 16
        num_kv_groups = 1

        # 混合：1 个很短，2 个中等，1 个很长
        seq_lens = [1, 30, 25, 80]
        num_tokens = sum(seq_lens)

        query = torch.randn(num_tokens, num_heads, head_dim, device=device)
        key = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)
        value = torch.randn(num_tokens, num_kv_heads, head_dim, device=device)

        key_cache = torch.zeros(30, block_size, num_kv_heads, head_dim, device=device)
        value_cache = torch.zeros(30, block_size, num_kv_heads, head_dim, device=device)

        block_tables = torch.tensor(
            [
                [0, -1, -1, -1, -1, -1],
                [1, 2, -1, -1, -1, -1],
                [3, 4, -1, -1, -1, -1],
                [5, 6, 7, 8, 9, -1],
            ],
            device=device,
        )
        context_lens = torch.zeros(batch_size, dtype=torch.int32, device=device)
        cu_seqlens = make_cu_seqlens(batch_size, seq_lens, device)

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
            num_kv_groups,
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
            num_kv_groups,
        )

        # Triton kernel 的浮点误差略大，使用更宽松的容差
        torch.testing.assert_close(output_triton, output_naive, rtol=5e-3, atol=5e-3)
