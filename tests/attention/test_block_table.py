"""BlockTable：逻辑块 → 物理块的映射表。"""

from minivllm.attention.block_table import BlockTable


class TestBlockTable:
    def test_init(self):
        table = BlockTable(block_size=16)
        assert table.block_size == 16
        assert table.num_blocks == 0
        assert table.block_ids == []

    def test_append_blocks(self):
        """追加顺序即逻辑顺序"""
        table = BlockTable(block_size=16)
        table.append_blocks([3, 7, 15])

        assert table.num_blocks == 3
        assert table.block_ids == [3, 7, 15]

    def test_append_is_incremental(self):
        """两次追加等价于一次追加全部"""
        table = BlockTable(block_size=16)
        table.append_blocks([1])
        table.append_blocks([2, 3])

        assert table.block_ids == [1, 2, 3]

    def test_clear(self):
        table = BlockTable(block_size=16)
        table.append_blocks([1, 2])
        table.clear()

        assert table.num_blocks == 0
        assert table.block_ids == []

    def test_repr(self):
        table = BlockTable(block_size=16)
        table.append_blocks([4, 5])

        assert "block_ids=[4, 5]" in repr(table)

    def test_tables_are_independent(self):
        """两个序列的表互不影响（默认工厂不共享 list）"""
        first = BlockTable(block_size=16)
        second = BlockTable(block_size=16)

        first.append_blocks([1])

        assert second.block_ids == []
