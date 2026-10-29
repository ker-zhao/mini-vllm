"""第 2/8 步：BlockTable —— 逻辑块到物理块的映射

前置阅读：sequence.py

一个序列的 KV cache 不属于它自己，而是散落在全局物理块池里。BlockTable 就是
"我的第 i 个逻辑块落在物理块几号"这张纸。整个文件不到 50 行，是 PagedAttention
最核心的那层间接。

不变量：
  1. `block_ids[i]` 是逻辑块 i 的物理块编号，顺序即逻辑顺序
  2. 表只记映射，不记填充了多少 token（那是 Sequence.num_computed_tokens）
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
