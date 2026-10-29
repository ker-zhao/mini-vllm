"""BlockTable：一个序列的逻辑块 → 物理块映射。

PagedAttention 的 KV cache 不属于某个序列，而是被切成固定大小的物理块。
序列只持有一张表，记着"我的第 i 个逻辑块在物理块的哪个位置"。
块里装了多少 token 不记在这里——那是 `Sequence.num_computed_tokens` 的职责，
两张表各记一份迟早会对不上。
"""

from dataclasses import dataclass, field


@dataclass
class BlockTable:
    """一个序列的块表。

    Attributes:
        block_size: 每个 block 能装多少 token（通常 16）
        block_ids: 物理块编号，按逻辑顺序排列

    Example:
        >>> table = BlockTable(block_size=16)
        >>> table.append_blocks([3, 7])   # 逻辑块 0→物理 3，逻辑块 1→物理 7
        >>> table.block_ids
        [3, 7]
    """

    block_size: int
    block_ids: list[int] = field(default_factory=list)

    def append_blocks(self, block_ids: list[int]) -> None:
        """在表尾追加物理块（逻辑顺序即追加顺序）。"""
        self.block_ids.extend(block_ids)

    @property
    def num_blocks(self) -> int:
        """已分配的块数，也是这张表的容量（以块计）。"""
        return len(self.block_ids)

    def clear(self) -> None:
        """清空表（不含释放物理块，那是 BlockManager.free 的事）。"""
        self.block_ids.clear()

    def __repr__(self) -> str:
        return f"BlockTable(block_size={self.block_size}, block_ids={self.block_ids})"
