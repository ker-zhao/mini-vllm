"""PagedAttention 内核微基准：Triton 实现对比 naive 参考实现。

不需要模型权重，只需要 CUDA。用法：

    python benchmarks/benchmark_paged_attention.py
"""

import time

import torch

from minivllm.attention.paged_attention_naive import paged_attention_naive
from minivllm.attention.paged_attention_triton import paged_attention_triton


def _make_inputs(
    batch_size: int,
    seq_len: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    is_prefill: bool,
    device: str = "cuda",
    dtype: torch.dtype = torch.float16,
):
    """构造一套 paged attention 输入，各序列的物理 block 互不重叠。"""
    block_size = 16
    if is_prefill:
        total_tokens = batch_size * seq_len
        query = torch.randn(total_tokens, num_heads, head_dim, device=device, dtype=dtype)
        key = torch.randn(total_tokens, num_kv_heads, head_dim, device=device, dtype=dtype)
        value = torch.randn(total_tokens, num_kv_heads, head_dim, device=device, dtype=dtype)
        context_lens = torch.zeros(batch_size, device=device, dtype=torch.int32)
        cu_seqlens = torch.arange(
            0, batch_size * seq_len + 1, seq_len, device=device, dtype=torch.int32
        )
        max_num_blocks = (seq_len + block_size - 1) // block_size
    else:
        query = torch.randn(batch_size, num_heads, head_dim, device=device, dtype=dtype)
        key = torch.randn(batch_size, num_kv_heads, head_dim, device=device, dtype=dtype)
        value = torch.randn(batch_size, num_kv_heads, head_dim, device=device, dtype=dtype)
        context_lens = torch.full((batch_size,), seq_len - 1, device=device, dtype=torch.int32)
        cu_seqlens = torch.arange(batch_size + 1, device=device, dtype=torch.int32)
        max_num_blocks = (seq_len + block_size - 1) // block_size

    num_blocks = batch_size * max_num_blocks + 10
    key_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_dim, device=device, dtype=dtype
    )
    value_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_dim, device=device, dtype=dtype
    )
    block_tables = torch.zeros((batch_size, max_num_blocks), device=device, dtype=torch.int32)
    for batch_idx in range(batch_size):
        block_tables[batch_idx] = torch.arange(
            batch_idx * max_num_blocks,
            (batch_idx + 1) * max_num_blocks,
            device=device,
            dtype=torch.int32,
        )

    return query, key, value, key_cache, value_cache, block_tables, context_lens, cu_seqlens


def benchmark(impl_fn, args, num_iterations: int) -> float:
    """返回单次调用的平均毫秒数（每次都用新的 cache，避免写入干扰复用）。"""
    query, key, value, key_cache, value_cache, block_tables, context_lens, cu_seqlens = args
    block_size = key_cache.shape[1]
    scale = 1.0 / (query.shape[-1] ** 0.5)

    def run():
        return impl_fn(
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

    for _ in range(5):
        run()
    torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(num_iterations):
        run()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / num_iterations * 1000


def main() -> None:
    if not torch.cuda.is_available():
        print("CUDA not available, skipping benchmarks")
        return

    configs = [
        # (batch, seq_len, num_heads, num_kv_heads, head_dim, is_prefill, name)
        (4, 128, 32, 8, 128, False, "Decode (batch=4, seq=128)"),
        (16, 128, 32, 8, 128, False, "Decode (batch=16, seq=128)"),
        (4, 512, 32, 8, 128, False, "Decode (batch=4, seq=512)"),
        (1, 128, 32, 8, 128, True, "Prefill (batch=1, seq=128)"),
        (4, 512, 32, 8, 128, True, "Prefill (batch=4, seq=512)"),
    ]

    print("=" * 78)
    print("PagedAttention: Triton vs Naive")
    print("=" * 78)

    for batch, seq, heads, kv_heads, head_dim, is_prefill, name in configs:
        args = _make_inputs(batch, seq, heads, kv_heads, head_dim, is_prefill)
        num_iterations = 50 if is_prefill else 100

        t_naive = benchmark(paged_attention_naive, args, num_iterations)
        t_triton = benchmark(paged_attention_triton, args, num_iterations)

        print(f"\n{name}")
        print(f"  Naive : {t_naive:8.3f} ms")
        print(f"  Triton: {t_triton:8.3f} ms")
        print(f"  Speedup: {t_naive / t_triton:.2f}x")


if __name__ == "__main__":
    main()
