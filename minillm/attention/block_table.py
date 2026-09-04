"""Block table for managing logical to physical block mapping."""

from dataclasses import dataclass, field


@dataclass
class BlockTable:
    """
    Block table for a sequence, managing logical to physical block mapping.

    在 Paged Attention 中，每个序列的 KV cache 被划分为固定大小的 blocks。
    BlockTable 维护从逻辑 block 到物理 block 的映射。

    Example:
        >>> block_table = BlockTable(block_size=16)
        >>> block_table.append_blocks([3, 7, 15])  # 分配了物理块 3, 7, 15
        >>> block_table.num_blocks()
        3
        >>> block_table.num_tokens()  # 可以存储 3 * 16 = 48 个 tokens
        48
        >>> block_table.num_filled_tokens = 35  # 实际只用了 35 个
        >>> block_table.num_free_slots()  # 还有 48 - 35 = 13 个空闲
        13

    Attributes:
        block_size: 每个 block 可存储的 token 数（通常为 16）
        block_ids: 物理 block IDs 列表（按逻辑顺序）
        num_filled_tokens: 已填充的 token 数（包括所有 blocks）
    """

    block_size: int
    block_ids: list[int] = field(default_factory=list)
    num_filled_tokens: int = 0

    def append_blocks(self, block_ids: list[int]) -> None:
        """
        添加新的 blocks 到 table 末尾.

        Args:
            block_ids: 要添加的物理 block IDs
        """
        self.block_ids.extend(block_ids)

    def append_block(self, block_id: int) -> None:
        """
        添加单个 block.

        Args:
            block_id: 物理 block ID
        """
        self.block_ids.append(block_id)

    def num_blocks(self) -> int:
        """返回当前 block 数量."""
        return len(self.block_ids)

    def num_tokens(self) -> int:
        """返回可存储的总 token 数（容量）."""
        return len(self.block_ids) * self.block_size

    def num_free_slots(self) -> int:
        """返回空闲 slot 数量."""
        return self.num_tokens() - self.num_filled_tokens

    def get_last_block_id(self) -> int | None:
        """
        返回最后一个 block 的物理 ID.

        Returns:
            最后一个 block ID，如果没有 block 则返回 None
        """
        if not self.block_ids:
            return None
        return self.block_ids[-1]

    def get_last_block_num_filled_tokens(self) -> int:
        """
        返回最后一个 block 中已填充的 token 数.

        Returns:
            最后一个 block 的填充 token 数（0 到 block_size 之间）
        """
        if not self.block_ids:
            return 0

        # 最后一个 block 的填充数 = num_filled_tokens % block_size
        # 特殊情况：如果刚好填满，则为 block_size
        remainder = self.num_filled_tokens % self.block_size
        if remainder == 0 and self.num_filled_tokens > 0:
            return self.block_size
        return remainder

    def is_last_block_full(self) -> bool:
        """检查最后一个 block 是否已满."""
        if not self.block_ids:
            return True  # 没有 block，可以认为是"满"的（需要分配新的）

        return self.get_last_block_num_filled_tokens() == self.block_size

    def clear(self) -> None:
        """清空 block table（释放所有 blocks）."""
        self.block_ids.clear()
        self.num_filled_tokens = 0

    def __repr__(self) -> str:
        """返回友好的字符串表示."""
        return (
            f"BlockTable(block_size={self.block_size}, "
            f"num_blocks={self.num_blocks()}, "
            f"block_ids={self.block_ids}, "
            f"num_filled_tokens={self.num_filled_tokens})"
        )
