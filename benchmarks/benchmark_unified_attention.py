"""Performance benchmark for unified attention."""

import time

import torch

from minillm.attention.paged_attention_naive import paged_attention_naive
from minillm.attention.paged_attention_unified import paged_attention_triton_unified


def benchmark_attention(
    impl_name: str,
    impl_fn,
    batch_size: int,
    seq_len: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    is_prefill: bool,
    num_iterations: int = 100,
):
    """Benchmark an attention implementation."""
    device = torch.device("cuda")
    dtype = torch.float16
    block_size = 16

    if is_prefill:
        # Prefill: 需要足够的 blocks 来存储所有 tokens
        max_num_blocks = ((batch_size * seq_len) + block_size - 1) // block_size + 1
    else:
        # Decode: 每个序列需要存储 seq_len 个 tokens
        max_num_blocks = (seq_len + block_size - 1) // block_size

    if is_prefill:
        # Prefill: 多个 query tokens
        total_tokens = batch_size * seq_len
        query = torch.randn(total_tokens, num_heads, head_dim, device=device, dtype=dtype)
        key = torch.randn(total_tokens, num_kv_heads, head_dim, device=device, dtype=dtype)
        value = torch.randn(total_tokens, num_kv_heads, head_dim, device=device, dtype=dtype)
        context_lens = torch.zeros(batch_size, device=device, dtype=torch.int32)
        # 每个序列贡献 seq_len 个 query token：cu_seqlens = [0, seq_len, ..., batch_size*seq_len]
        cu_seqlens = torch.arange(
            0, batch_size * seq_len + 1, seq_len, device=device, dtype=torch.int32
        )
    else:
        # Decode: 每个序列 1 个 query token
        query = torch.randn(batch_size, num_heads, head_dim, device=device, dtype=dtype)
        key = torch.randn(batch_size, num_kv_heads, head_dim, device=device, dtype=dtype)
        value = torch.randn(batch_size, num_kv_heads, head_dim, device=device, dtype=dtype)
        context_lens = torch.full((batch_size,), seq_len - 1, device=device, dtype=torch.int32)
        # 每个序列 1 个 query token：cu_seqlens = [0, 1, ..., batch_size]
        cu_seqlens = torch.arange(batch_size + 1, device=device, dtype=torch.int32)

    num_blocks = batch_size * max_num_blocks + 10
    key_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_dim, device=device, dtype=dtype
    )
    value_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_dim, device=device, dtype=dtype
    )
    # 为每个序列分配互不重叠的物理 block（与真实使用方式一致）
    block_tables = torch.zeros((batch_size, max_num_blocks), device=device, dtype=torch.int32)
    for batch_idx in range(batch_size):
        block_tables[batch_idx] = torch.arange(
            batch_idx * max_num_blocks,
            (batch_idx + 1) * max_num_blocks,
            device=device,
            dtype=torch.int32,
        )

    scale = 1.0 / (head_dim**0.5)
    num_kv_groups = num_heads // num_kv_heads

    # Warmup
    for _ in range(5):
        _ = impl_fn(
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
    torch.cuda.synchronize()

    # Benchmark
    start = time.perf_counter()
    for _ in range(num_iterations):
        _ = impl_fn(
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
    torch.cuda.synchronize()
    end = time.perf_counter()

    return (end - start) / num_iterations * 1000


def main():
    """Run performance benchmarks."""
    if not torch.cuda.is_available():
        print("CUDA not available, skipping benchmarks")
        return

    print("=" * 80)
    print("Unified Attention Performance Benchmark")
    print("=" * 80)

    configs = [
        # (batch_size, seq_len, num_heads, num_kv_heads, head_dim, is_prefill, name)
        (4, 128, 32, 8, 128, False, "Decode (batch=4, seq=128)"),
        (8, 128, 32, 8, 128, False, "Decode (batch=8, seq=128)"),
        (16, 128, 32, 8, 128, False, "Decode (batch=16, seq=128)"),
        (4, 512, 32, 8, 128, False, "Decode (batch=4, seq=512)"),
        (1, 128, 32, 8, 128, True, "Prefill (batch=1, seq=128)"),
        (2, 256, 32, 8, 128, True, "Prefill (batch=2, seq=256)"),
        (4, 512, 32, 8, 128, True, "Prefill (batch=4, seq=512)"),
    ]

    for batch_size, seq_len, num_heads, num_kv_heads, head_dim, is_prefill, name in configs:
        print(f"\n{name}")
        print("-" * 80)

        # Benchmark naive
        time_naive = benchmark_attention(
            "Naive",
            paged_attention_naive,
            batch_size,
            seq_len,
            num_heads,
            num_kv_heads,
            head_dim,
            is_prefill,
            num_iterations=50 if is_prefill else 100,
        )

        # Benchmark unified
        time_unified = benchmark_attention(
            "Unified",
            paged_attention_triton_unified,
            batch_size,
            seq_len,
            num_heads,
            num_kv_heads,
            head_dim,
            is_prefill,
            num_iterations=50 if is_prefill else 100,
        )

        speedup = time_naive / time_unified
        print(f"  Naive:   {time_naive:.3f} ms")
        print(f"  Unified: {time_unified:.3f} ms")
        print(f"  Speedup: {speedup:.2f}x")

        # Color output
        if speedup > 1.5:
            print("  🚀 Significant speedup!")
        elif speedup > 1.0:
            print("  ✓ Faster")
        else:
            print("  ⚠️  Slower (may need tuning)")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
