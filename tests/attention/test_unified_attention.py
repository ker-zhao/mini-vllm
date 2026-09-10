"""Test unified triton attention implementation."""

import pytest
import torch

from minillm.attention.paged_attention_naive import paged_attention_naive
from minillm.attention.paged_attention_unified import paged_attention_triton_unified

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available",
)


def make_cu_seqlens(batch_size: int, num_tokens_per_seq: list[int], device) -> torch.Tensor:
    """
    构造 cu_seqlens tensor。

    Args:
        batch_size: batch 大小
        num_tokens_per_seq: 每个序列的 token 数量列表
        device: 设备

    Returns:
        cu_seqlens: shape [batch_size + 1]
    """
    cu_seqlens = torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
    for i in range(batch_size):
        cu_seqlens[i + 1] = cu_seqlens[i] + num_tokens_per_seq[i]
    return cu_seqlens


def test_unified_attention_decode():
    """测试 unified attention 的 decode 场景."""
    batch_size = 4
    num_heads = 8
    num_kv_heads = 4
    head_dim = 128
    block_size = 16
    max_num_blocks = 4

    device = torch.device("cuda")
    dtype = torch.float16

    # 创建测试数据
    query = torch.randn(batch_size, num_heads, head_dim, device=device, dtype=dtype)
    key = torch.randn(batch_size, num_kv_heads, head_dim, device=device, dtype=dtype)
    value = torch.randn(batch_size, num_kv_heads, head_dim, device=device, dtype=dtype)

    # 创建 KV cache
    num_blocks = 20
    key_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_dim, device=device, dtype=dtype
    )
    value_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_dim, device=device, dtype=dtype
    )

    # Block tables - 确保每个序列使用不重叠的物理块（模拟真实场景）
    # Seq 0: blocks 0-3, Seq 1: blocks 4-7, Seq 2: blocks 8-11, Seq 3: blocks 12-15
    block_tables = torch.zeros((batch_size, max_num_blocks), device=device, dtype=torch.int32)
    for i in range(batch_size):
        block_tables[i] = torch.arange(
            i * max_num_blocks, (i + 1) * max_num_blocks, device=device, dtype=torch.int32
        )

    # Context lengths (每个序列已有的 token 数)
    context_lens = torch.tensor([15, 30, 45, 50], device=device, dtype=torch.int32)

    # cu_seqlens - decode 模式，每个序列 1 个 token
    cu_seqlens = make_cu_seqlens(batch_size, [1, 1, 1, 1], device)

    scale = 1.0 / (head_dim**0.5)
    num_kv_groups = num_heads // num_kv_heads

    # 运行 unified attention
    output_unified = paged_attention_triton_unified(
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

    # 运行 naive 实现作为参考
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

    # 验证输出形状
    assert output_unified.shape == (batch_size, num_heads, head_dim)

    # 验证输出值接近
    torch.testing.assert_close(output_unified, output_naive, rtol=1e-2, atol=1e-2)

    print("✓ Decode test passed")


def test_unified_attention_prefill():
    """测试 unified attention 的 prefill 场景."""
    batch_size = 2
    num_heads = 8
    num_kv_heads = 4
    head_dim = 128
    block_size = 16
    max_num_blocks = 8

    device = torch.device("cuda")
    dtype = torch.float16

    # Prefill: 每个序列有多个 query tokens
    seq_lens = [10, 15]  # 每个序列的 query token 数
    total_tokens = sum(seq_lens)

    # 创建测试数据
    query = torch.randn(total_tokens, num_heads, head_dim, device=device, dtype=dtype)
    key = torch.randn(total_tokens, num_kv_heads, head_dim, device=device, dtype=dtype)
    value = torch.randn(total_tokens, num_kv_heads, head_dim, device=device, dtype=dtype)

    # 创建 KV cache
    num_blocks = 30
    key_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_dim, device=device, dtype=dtype
    )
    value_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_dim, device=device, dtype=dtype
    )

    # Block tables - 确保每个序列使用不重叠的物理块（模拟真实场景）
    # Seq 0 使用 blocks 0-7, Seq 1 使用 blocks 8-15
    block_tables = torch.zeros((batch_size, max_num_blocks), device=device, dtype=torch.int32)
    block_tables[0] = torch.arange(0, max_num_blocks, device=device, dtype=torch.int32)
    block_tables[1] = torch.arange(
        max_num_blocks, 2 * max_num_blocks, device=device, dtype=torch.int32
    )

    # Context lengths (prefill 开始时为 0)
    context_lens = torch.tensor([0, 0], device=device, dtype=torch.int32)

    # cu_seqlens - prefill 模式
    cu_seqlens = make_cu_seqlens(batch_size, seq_lens, device)

    scale = 1.0 / (head_dim**0.5)
    num_kv_groups = num_heads // num_kv_heads

    # 运行 unified attention
    output_unified = paged_attention_triton_unified(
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

    # 运行 naive 实现作为参考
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

    # 验证输出形状
    assert output_unified.shape == (total_tokens, num_heads, head_dim)

    # 验证输出值接近
    torch.testing.assert_close(output_unified, output_naive, rtol=1e-2, atol=1e-2)

    print("✓ Prefill test passed")


def test_unified_attention_mixed_batch():
    """测试 unified attention 处理混合 batch（部分序列有历史，部分是新的）."""
    batch_size = 3
    num_heads = 8
    num_kv_heads = 4
    head_dim = 64
    block_size = 16
    max_num_blocks = 6

    device = torch.device("cuda")
    dtype = torch.float16

    # 混合场景：
    # - 序列 0: 继续生成 (decode, 已有 20 tokens)
    # - 序列 1: 继续生成 (decode, 已有 35 tokens)
    # - 序列 2: 新 prefill (prefill, 已有 0 tokens, 新增 8 tokens)
    context_lens = torch.tensor([20, 35, 0], device=device, dtype=torch.int32)
    seq_lens = [1, 1, 8]  # decode: 1 token, prefill: 8 tokens
    total_tokens = sum(seq_lens)

    # 创建测试数据
    query = torch.randn(total_tokens, num_heads, head_dim, device=device, dtype=dtype)
    key = torch.randn(total_tokens, num_kv_heads, head_dim, device=device, dtype=dtype)
    value = torch.randn(total_tokens, num_kv_heads, head_dim, device=device, dtype=dtype)

    # 创建 KV cache
    num_blocks = 30
    key_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_dim, device=device, dtype=dtype
    )
    value_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_dim, device=device, dtype=dtype
    )

    # Block tables - 确保每个序列使用不重叠的物理块（模拟真实场景）
    # Seq 0: blocks 0-5, Seq 1: blocks 6-11, Seq 2: blocks 12-17
    block_tables = torch.zeros((batch_size, max_num_blocks), device=device, dtype=torch.int32)
    for i in range(batch_size):
        block_tables[i] = torch.arange(
            i * max_num_blocks, (i + 1) * max_num_blocks, device=device, dtype=torch.int32
        )

    # cu_seqlens - 混合模式
    cu_seqlens = make_cu_seqlens(batch_size, seq_lens, device)

    scale = 1.0 / (head_dim**0.5)
    num_kv_groups = num_heads // num_kv_heads

    # 运行 unified attention
    output_unified = paged_attention_triton_unified(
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

    # 运行 naive 实现作为参考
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

    # 验证输出形状
    assert output_unified.shape == (total_tokens, num_heads, head_dim)

    # 验证输出值接近
    torch.testing.assert_close(output_unified, output_naive, rtol=1e-2, atol=1e-2)

    print("✓ Mixed batch test passed")


def test_unified_attention_gqa():
    """测试 unified attention 的 GQA 支持."""
    batch_size = 2
    num_heads = 32
    num_kv_heads = 8  # GQA: 32 / 8 = 4 groups
    head_dim = 128
    block_size = 16
    max_num_blocks = 4

    device = torch.device("cuda")
    dtype = torch.float16

    # Decode 场景
    query = torch.randn(batch_size, num_heads, head_dim, device=device, dtype=dtype)
    key = torch.randn(batch_size, num_kv_heads, head_dim, device=device, dtype=dtype)
    value = torch.randn(batch_size, num_kv_heads, head_dim, device=device, dtype=dtype)

    # 创建 KV cache
    num_blocks = 20
    key_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_dim, device=device, dtype=dtype
    )
    value_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_dim, device=device, dtype=dtype
    )

    # Block tables - 确保每个序列使用不重叠的物理块（模拟真实场景）
    # Seq 0: blocks 0-3, Seq 1: blocks 4-7
    block_tables = torch.zeros((batch_size, max_num_blocks), device=device, dtype=torch.int32)
    for i in range(batch_size):
        block_tables[i] = torch.arange(
            i * max_num_blocks, (i + 1) * max_num_blocks, device=device, dtype=torch.int32
        )

    # Context lengths
    context_lens = torch.tensor([25, 40], device=device, dtype=torch.int32)

    # cu_seqlens - decode 模式
    cu_seqlens = make_cu_seqlens(batch_size, [1, 1], device)

    scale = 1.0 / (head_dim**0.5)
    num_kv_groups = num_heads // num_kv_heads

    # 运行 unified attention
    output_unified = paged_attention_triton_unified(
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

    # 运行 naive 实现作为参考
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

    # 验证输出形状
    assert output_unified.shape == (batch_size, num_heads, head_dim)

    # 验证输出值接近
    torch.testing.assert_close(output_unified, output_naive, rtol=1e-2, atol=1e-2)

    print("✓ GQA test passed")


if __name__ == "__main__":
    if torch.cuda.is_available():
        print("Running unified attention tests...")
        test_unified_attention_decode()
        test_unified_attention_prefill()
        test_unified_attention_mixed_batch()
        test_unified_attention_gqa()
        print("\n✓ All tests passed!")
    else:
        print("CUDA not available, skipping tests")
