"""Tests for BlockTable."""

import pytest

from minillm.attention.block_table import BlockTable


class TestBlockTable:
    """Test BlockTable functionality."""

    def test_init(self):
        """测试初始化."""
        block_table = BlockTable(block_size=16)
        assert block_table.block_size == 16
        assert block_table.num_blocks() == 0
        assert block_table.num_tokens() == 0
        assert block_table.num_filled_tokens == 0

    def test_append_blocks(self):
        """测试添加多个 blocks."""
        block_table = BlockTable(block_size=16)
        block_table.append_blocks([3, 7, 15])

        assert block_table.num_blocks() == 3
        assert block_table.block_ids == [3, 7, 15]
        assert block_table.num_tokens() == 48  # 3 * 16

    def test_append_block(self):
        """测试添加单个 block."""
        block_table = BlockTable(block_size=16)
        block_table.append_block(5)
        block_table.append_block(10)

        assert block_table.num_blocks() == 2
        assert block_table.block_ids == [5, 10]

    def test_num_free_slots(self):
        """测试空闲 slot 计算."""
        block_table = BlockTable(block_size=16)
        block_table.append_blocks([1, 2, 3])

        # 总容量 48，填充 35
        block_table.num_filled_tokens = 35
        assert block_table.num_free_slots() == 13

        # 填充完全
        block_table.num_filled_tokens = 48
        assert block_table.num_free_slots() == 0

    def test_get_last_block_id(self):
        """测试获取最后一个 block ID."""
        block_table = BlockTable(block_size=16)

        # 没有 block
        assert block_table.get_last_block_id() is None

        # 添加 blocks
        block_table.append_blocks([3, 7, 15])
        assert block_table.get_last_block_id() == 15

    def test_get_last_block_num_filled_tokens(self):
        """测试获取最后一个 block 的填充数."""
        block_table = BlockTable(block_size=16)

        # 没有 block
        assert block_table.get_last_block_num_filled_tokens() == 0

        block_table.append_blocks([1, 2, 3])

        # 填充 35 个 tokens: block 1 (16), block 2 (16), block 3 (3)
        block_table.num_filled_tokens = 35
        assert block_table.get_last_block_num_filled_tokens() == 3

        # 填充 32 个 tokens: block 1 (16), block 2 (16), block 3 (0)
        block_table.num_filled_tokens = 32
        assert block_table.get_last_block_num_filled_tokens() == 16  # 刚好填满，应该是 block_size

        # 填充 48 个 tokens: 所有 blocks 都满
        block_table.num_filled_tokens = 48
        assert block_table.get_last_block_num_filled_tokens() == 16

        # 填充 17 个 tokens: block 1 (16), block 2 (1), block 3 (0)
        block_table.num_filled_tokens = 17
        assert block_table.get_last_block_num_filled_tokens() == 1

    def test_is_last_block_full(self):
        """测试最后一个 block 是否已满."""
        block_table = BlockTable(block_size=16)

        # 没有 block，认为是满的
        assert block_table.is_last_block_full() is True

        block_table.append_blocks([1, 2, 3])

        # 部分填充
        block_table.num_filled_tokens = 35
        assert block_table.is_last_block_full() is False

        # 填充到刚好满两个 block
        block_table.num_filled_tokens = 32
        assert block_table.is_last_block_full() is True

        # 填充完全
        block_table.num_filled_tokens = 48
        assert block_table.is_last_block_full() is True

    def test_clear(self):
        """测试清空 block table."""
        block_table = BlockTable(block_size=16)
        block_table.append_blocks([1, 2, 3])
        block_table.num_filled_tokens = 35

        block_table.clear()

        assert block_table.num_blocks() == 0
        assert block_table.num_filled_tokens == 0
        assert block_table.block_ids == []

    def test_repr(self):
        """测试字符串表示."""
        block_table = BlockTable(block_size=16)
        block_table.append_blocks([3, 7])
        block_table.num_filled_tokens = 20

        repr_str = repr(block_table)
        assert "block_size=16" in repr_str
        assert "num_blocks=2" in repr_str
        assert "block_ids=[3, 7]" in repr_str
        assert "num_filled_tokens=20" in repr_str

    def test_edge_case_empty_table(self):
        """测试空 table 的边界情况."""
        block_table = BlockTable(block_size=16)

        assert block_table.num_blocks() == 0
        assert block_table.num_tokens() == 0
        assert block_table.num_free_slots() == 0
        assert block_table.get_last_block_id() is None
        assert block_table.get_last_block_num_filled_tokens() == 0
        assert block_table.is_last_block_full() is True

    def test_edge_case_single_token(self):
        """测试单个 token 的情况."""
        block_table = BlockTable(block_size=16)
        block_table.append_block(5)
        block_table.num_filled_tokens = 1

        assert block_table.num_blocks() == 1
        assert block_table.num_tokens() == 16
        assert block_table.num_free_slots() == 15
        assert block_table.get_last_block_num_filled_tokens() == 1
        assert block_table.is_last_block_full() is False

    def test_different_block_sizes(self):
        """测试不同的 block size."""
        # block_size = 8
        block_table = BlockTable(block_size=8)
        block_table.append_blocks([1, 2])
        block_table.num_filled_tokens = 10

        assert block_table.num_tokens() == 16
        assert block_table.get_last_block_num_filled_tokens() == 2
        assert block_table.is_last_block_full() is False

        # block_size = 32
        block_table = BlockTable(block_size=32)
        block_table.append_blocks([10, 20])
        block_table.num_filled_tokens = 50

        assert block_table.num_tokens() == 64
        assert block_table.get_last_block_num_filled_tokens() == 18
        assert block_table.is_last_block_full() is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
