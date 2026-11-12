"""第 3/8 步：BlockManager —— 物理 KV 池

前置阅读：attention/block_table.py

所有序列共享同一块物理 KV cache，形状是 [num_layers, num_blocks, block_size,
num_kv_heads, head_dim]。BlockManager 只做三件事：分配（allocate）、回收（free）、
把某一层的物理张量交出去（get_physical_kv_cache / get_all_kv_cache）。

不变量：
  1. `free_blocks` 是**唯一**的空闲块来源，allocate/free 都必须经过它
  2. 分配的块在释放前不会被再次分配（不做换出/换入）
  3. 张量布局与 Triton kernel 的预期一致：block 维在外、slot 维在内
"""

import random
from collections import deque

import torch


class BlockManager:
    """
    管理 KV cache blocks 的分配、释放和物理存储.

    BlockManager 负责：
    1. 维护物理 KV cache tensor（在 GPU 内存中）
    2. 管理空闲 block 队列
    3. 分配和释放 blocks

    物理 KV cache 的布局：
        key_cache: [num_blocks, block_size, num_kv_heads, head_dim]
        value_cache: [num_blocks, block_size, num_kv_heads, head_dim]

    Example:
        >>> manager = BlockManager(
        ...     block_size=16,
        ...     num_blocks=100,
        ...     num_layers=32,
        ...     num_kv_heads=8,
        ...     head_dim=128,
        ...     dtype=torch.float16,
        ...     device="cuda"
        ... )
        >>> block_ids = manager.allocate(3)  # 分配 3 个 blocks
        >>> print(block_ids)
        [0, 1, 2]
        >>> manager.free(block_ids)  # 释放 blocks
        >>> print(manager.get_num_free_blocks())
        100
    """

    def __init__(
        self,
        block_size: int,
        num_blocks: int,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.float16,
        device: str = "cuda",
        shuffle_blocks: bool = True,
        shuffle_seed: int | None = None,
    ):
        """
        初始化 BlockManager.

        Args:
            block_size: 每个 block 的 token 数（通常为 16）
            num_blocks: 总 block 数（GPU 内存中）
            num_layers: 模型层数
            num_kv_heads: KV heads 数量（用于 GQA）
            head_dim: Head 维度
            dtype: 数据类型（通常为 float16 或 bfloat16）
            device: 设备（cuda 或 cpu）
            shuffle_blocks: 是否打散物理块顺序（默认 True，用于测试和优化内存访问）
            shuffle_seed: 打散时使用的随机种子（None 表示使用随机种子）
        """
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = device
        self.shuffle_blocks = shuffle_blocks
        self.shuffle_seed = shuffle_seed

        # 初始化物理 KV cache
        # Shape: [num_layers, num_blocks, block_size, num_kv_heads, head_dim]
        self.key_cache = torch.zeros(
            num_layers,
            num_blocks,
            block_size,
            num_kv_heads,
            head_dim,
            dtype=dtype,
            device=device,
        )
        self.value_cache = torch.zeros(
            num_layers,
            num_blocks,
            block_size,
            num_kv_heads,
            head_dim,
            dtype=dtype,
            device=device,
        )

        # 初始化空闲 block 队列（FIFO）
        # 打散物理块顺序以避免总是分配连续的块，这样可以：
        # 1. 更真实地测试 paged attention 的非连续内存访问
        # 2. 潜在地提高缓存局部性（不同序列的块交错分布）
        block_ids = list(range(num_blocks))
        if shuffle_blocks:
            rng = random.Random(shuffle_seed)
            rng.shuffle(block_ids)
        self.free_blocks: deque[int] = deque(block_ids)

    def allocate(self, num_blocks: int) -> list[int]:
        """
        分配指定数量的 blocks.

        Args:
            num_blocks: 要分配的 block 数量

        Returns:
            分配的 block IDs 列表

        Raises:
            ValueError: 如果没有足够的空闲 blocks
        """
        if num_blocks > len(self.free_blocks):
            raise ValueError(
                f"Cannot allocate {num_blocks} blocks. "
                f"Only {len(self.free_blocks)} blocks available."
            )

        allocated_blocks = []
        for _ in range(num_blocks):
            block_id = self.free_blocks.popleft()
            allocated_blocks.append(block_id)

        return allocated_blocks

    def free(self, block_ids: list[int]) -> None:
        """
        释放 blocks.

        Args:
            block_ids: 要释放的 block IDs

        Note:
            释放的 blocks 会被添加到空闲队列末尾
        """
        for block_id in block_ids:
            if block_id < 0 or block_id >= self.num_blocks:
                raise ValueError(f"Invalid block_id: {block_id}")
            self.free_blocks.append(block_id)

    def can_allocate(self, num_blocks: int) -> bool:
        """
        检查是否可以分配指定数量的 blocks.

        Args:
            num_blocks: 要检查的 block 数量

        Returns:
            是否有足够的空闲 blocks
        """
        return num_blocks <= len(self.free_blocks)

    def get_num_free_blocks(self) -> int:
        """
        获取空闲 block 数量.

        Returns:
            空闲 block 数量
        """
        return len(self.free_blocks)

    def get_num_allocated_blocks(self) -> int:
        """
        获取已分配的 block 数量.

        Returns:
            已分配的 block 数量
        """
        return self.num_blocks - len(self.free_blocks)

    def get_physical_kv_cache(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        获取指定层的物理 KV cache tensor.

        Args:
            layer_idx: 层索引（0 到 num_layers-1）

        Returns:
            (key_cache, value_cache) tuple
            key_cache: [num_blocks, block_size, num_kv_heads, head_dim]
            value_cache: [num_blocks, block_size, num_kv_heads, head_dim]
        """
        if layer_idx < 0 or layer_idx >= self.num_layers:
            raise ValueError(f"Invalid layer_idx: {layer_idx}")

        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def get_all_kv_cache(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        获取所有层的 KV cache.

        Returns:
            (key_cache, value_cache) tuple
            key_cache: [num_layers, num_blocks, block_size, num_kv_heads, head_dim]
            value_cache: [num_layers, num_blocks, block_size, num_kv_heads, head_dim]
        """
        return self.key_cache, self.value_cache

    def clear(self) -> None:
        """
        清空所有 blocks（重置为空闲状态）.

        Note:
            这会重置 KV cache 为零，并将所有 blocks 标记为空闲
            清空时会重新打散块顺序（如果启用了 shuffle_blocks）
        """
        self.key_cache.zero_()
        self.value_cache.zero_()
        block_ids = list(range(self.num_blocks))
        if self.shuffle_blocks:
            rng = random.Random(self.shuffle_seed)
            rng.shuffle(block_ids)
        self.free_blocks = deque(block_ids)

    def get_memory_usage(self) -> dict[str, float]:
        """
        获取内存使用情况.

        Returns:
            包含内存统计的字典
        """
        bytes_per_element = self.key_cache.element_size()
        cache_size_bytes = (
            self.num_layers
            * self.num_blocks
            * self.block_size
            * self.num_kv_heads
            * self.head_dim
            * bytes_per_element
            * 2  # key + value
        )

        return {
            "total_blocks": self.num_blocks,
            "free_blocks": self.get_num_free_blocks(),
            "allocated_blocks": self.get_num_allocated_blocks(),
            "utilization": self.get_num_allocated_blocks() / self.num_blocks,
            "cache_size_bytes": cache_size_bytes,
            "cache_size_mb": cache_size_bytes / (1024 * 1024),
            "cache_size_gb": cache_size_bytes / (1024 * 1024 * 1024),
        }

    def __repr__(self) -> str:
        """返回友好的字符串表示."""
        stats = self.get_memory_usage()
        return (
            f"BlockManager(\n"
            f"  block_size={self.block_size},\n"
            f"  num_blocks={self.num_blocks},\n"
            f"  num_layers={self.num_layers},\n"
            f"  num_kv_heads={self.num_kv_heads},\n"
            f"  head_dim={self.head_dim},\n"
            f"  dtype={self.dtype},\n"
            f"  device={self.device},\n"
            f"  free_blocks={stats['free_blocks']},\n"
            f"  allocated_blocks={stats['allocated_blocks']},\n"
            f"  utilization={stats['utilization']:.2%},\n"
            f"  cache_size={stats['cache_size_mb']:.2f} MB\n"
            f")"
        )
