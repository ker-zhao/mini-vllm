"""Tests for BlockManager."""

import pytest
import torch

from minivllm.attention.block_manager import BlockManager


class TestBlockManager:
    """Test BlockManager functionality."""

    @pytest.fixture
    def block_manager(self):
        """创建一个测试用的 BlockManager."""
        return BlockManager(
            block_size=16,
            num_blocks=10,
            num_layers=4,
            num_kv_heads=8,
            head_dim=128,
            dtype=torch.float16,
            device="cpu",  # 使用 CPU 进行测试
            shuffle_blocks=False,  # 测试中禁用打散，保持确定性
        )

    def test_init(self, block_manager):
        """测试初始化."""
        assert block_manager.block_size == 16
        assert block_manager.num_blocks == 10
        assert block_manager.num_layers == 4
        assert block_manager.num_kv_heads == 8
        assert block_manager.head_dim == 128
        assert block_manager.dtype == torch.float16
        assert block_manager.device == "cpu"

        # 检查 KV cache 形状
        assert block_manager.key_cache.shape == (4, 10, 16, 8, 128)
        assert block_manager.value_cache.shape == (4, 10, 16, 8, 128)

        # 初始时所有 blocks 都应该是空闲的
        assert block_manager.get_num_free_blocks() == 10
        assert block_manager.get_num_allocated_blocks() == 0

    def test_allocate_single(self, block_manager):
        """测试分配单个 block."""
        block_ids = block_manager.allocate(1)

        assert len(block_ids) == 1
        assert block_ids[0] == 0  # 第一个分配的应该是 block 0
        assert block_manager.get_num_free_blocks() == 9
        assert block_manager.get_num_allocated_blocks() == 1

    def test_allocate_multiple(self, block_manager):
        """测试分配多个 blocks."""
        block_ids = block_manager.allocate(5)

        assert len(block_ids) == 5
        assert block_ids == [0, 1, 2, 3, 4]
        assert block_manager.get_num_free_blocks() == 5
        assert block_manager.get_num_allocated_blocks() == 5

    def test_allocate_all(self, block_manager):
        """测试分配所有 blocks."""
        block_ids = block_manager.allocate(10)

        assert len(block_ids) == 10
        assert block_ids == list(range(10))
        assert block_manager.get_num_free_blocks() == 0
        assert block_manager.get_num_allocated_blocks() == 10

    def test_allocate_insufficient(self, block_manager):
        """测试分配超过可用 blocks 数量."""
        # 先分配 8 个
        block_manager.allocate(8)

        # 尝试再分配 5 个（只剩 2 个）
        with pytest.raises(ValueError, match="Cannot allocate 5 blocks"):
            block_manager.allocate(5)

    def test_free_blocks(self, block_manager):
        """测试释放 blocks."""
        # 分配 5 个
        block_ids = block_manager.allocate(5)
        assert block_manager.get_num_free_blocks() == 5

        # 释放 3 个
        block_manager.free(block_ids[:3])
        assert block_manager.get_num_free_blocks() == 8
        assert block_manager.get_num_allocated_blocks() == 2

        # 再次释放剩余的
        block_manager.free(block_ids[3:])
        assert block_manager.get_num_free_blocks() == 10
        assert block_manager.get_num_allocated_blocks() == 0

    def test_free_invalid_block_id(self, block_manager):
        """测试释放无效的 block ID."""
        with pytest.raises(ValueError, match="Invalid block_id: -1"):
            block_manager.free([-1])

        with pytest.raises(ValueError, match="Invalid block_id: 100"):
            block_manager.free([100])

    def test_can_allocate(self, block_manager):
        """测试检查是否可以分配."""
        assert block_manager.can_allocate(5) is True
        assert block_manager.can_allocate(10) is True
        assert block_manager.can_allocate(11) is False

        # 分配 8 个后
        block_manager.allocate(8)
        assert block_manager.can_allocate(2) is True
        assert block_manager.can_allocate(3) is False

    def test_get_physical_kv_cache(self, block_manager):
        """测试获取物理 KV cache."""
        key_cache, value_cache = block_manager.get_physical_kv_cache(0)

        assert key_cache.shape == (10, 16, 8, 128)
        assert value_cache.shape == (10, 16, 8, 128)
        assert key_cache.dtype == torch.float16
        assert value_cache.dtype == torch.float16

        # 测试不同层
        key_cache_2, value_cache_2 = block_manager.get_physical_kv_cache(2)
        assert key_cache_2.shape == (10, 16, 8, 128)

    def test_get_physical_kv_cache_invalid_layer(self, block_manager):
        """测试获取无效层的 KV cache."""
        with pytest.raises(ValueError, match="Invalid layer_idx: -1"):
            block_manager.get_physical_kv_cache(-1)

        with pytest.raises(ValueError, match="Invalid layer_idx: 4"):
            block_manager.get_physical_kv_cache(4)

    def test_get_all_kv_cache(self, block_manager):
        """测试获取所有 KV cache."""
        key_cache, value_cache = block_manager.get_all_kv_cache()

        assert key_cache.shape == (4, 10, 16, 8, 128)
        assert value_cache.shape == (4, 10, 16, 8, 128)

    def test_clear(self, block_manager):
        """测试清空 blocks."""
        # 分配一些 blocks
        block_manager.allocate(5)
        assert block_manager.get_num_free_blocks() == 5

        # 修改 KV cache（写入一些非零值）
        key_cache, _ = block_manager.get_physical_kv_cache(0)
        key_cache[0, 0, 0, 0] = 1.0

        # 清空
        block_manager.clear()

        # 检查状态
        assert block_manager.get_num_free_blocks() == 10
        assert block_manager.get_num_allocated_blocks() == 0

        # 检查 KV cache 是否被清零
        key_cache, value_cache = block_manager.get_all_kv_cache()
        assert torch.all(key_cache == 0)
        assert torch.all(value_cache == 0)

    def test_allocate_and_free_sequence(self, block_manager):
        """测试分配和释放的序列."""
        # 分配
        blocks_1 = block_manager.allocate(3)  # [0, 1, 2]
        block_manager.allocate(2)  # [3, 4]
        assert block_manager.get_num_free_blocks() == 5

        # 释放第一组
        block_manager.free(blocks_1)
        assert block_manager.get_num_free_blocks() == 8

        # 再次分配
        # free_blocks 现在是: [5, 6, 7, 8, 9, 0, 1, 2]（未使用的在前，释放的在后）
        blocks_3 = block_manager.allocate(2)
        assert blocks_3 == [5, 6]  # 从剩余的未使用 blocks 中分配

    def test_memory_usage(self, block_manager):
        """测试内存使用统计."""
        stats = block_manager.get_memory_usage()

        assert stats["total_blocks"] == 10
        assert stats["free_blocks"] == 10
        assert stats["allocated_blocks"] == 0
        assert stats["utilization"] == 0.0

        # 计算预期的缓存大小
        # 4 layers * 10 blocks * 16 tokens * 8 heads * 128 dim * 2 bytes (float16) * 2 (key+value)
        expected_bytes = 4 * 10 * 16 * 8 * 128 * 2 * 2
        assert stats["cache_size_bytes"] == expected_bytes

        # 分配一些 blocks
        block_manager.allocate(3)
        stats = block_manager.get_memory_usage()
        assert stats["free_blocks"] == 7
        assert stats["allocated_blocks"] == 3
        assert stats["utilization"] == 0.3

    def test_repr(self, block_manager):
        """测试字符串表示."""
        repr_str = repr(block_manager)

        assert "block_size=16" in repr_str
        assert "num_blocks=10" in repr_str
        assert "num_layers=4" in repr_str
        assert "free_blocks=10" in repr_str
        assert "allocated_blocks=0" in repr_str
        assert "utilization=0.00%" in repr_str

    def test_different_dtypes(self):
        """测试不同的数据类型."""
        # float32
        manager = BlockManager(
            block_size=16,
            num_blocks=5,
            num_layers=2,
            num_kv_heads=4,
            head_dim=64,
            dtype=torch.float32,
            device="cpu",
            shuffle_blocks=False,
        )
        assert manager.key_cache.dtype == torch.float32

        # bfloat16
        manager = BlockManager(
            block_size=16,
            num_blocks=5,
            num_layers=2,
            num_kv_heads=4,
            head_dim=64,
            dtype=torch.bfloat16,
            device="cpu",
            shuffle_blocks=False,
        )
        assert manager.key_cache.dtype == torch.bfloat16

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_device(self):
        """测试 CUDA 设备."""
        manager = BlockManager(
            block_size=16,
            num_blocks=5,
            num_layers=2,
            num_kv_heads=4,
            head_dim=64,
            dtype=torch.float16,
            device="cuda",
            shuffle_blocks=False,
        )

        assert manager.key_cache.device.type == "cuda"
        assert manager.value_cache.device.type == "cuda"

    def test_edge_case_zero_free_blocks(self, block_manager):
        """测试没有空闲 blocks 的边界情况."""
        # 分配所有 blocks
        block_manager.allocate(10)
        assert block_manager.get_num_free_blocks() == 0
        assert block_manager.can_allocate(1) is False

        # 尝试分配应该失败
        with pytest.raises(ValueError):
            block_manager.allocate(1)

    def test_shuffle_blocks(self):
        """测试块打散功能."""
        # 创建启用打散的 BlockManager，使用固定种子确保可重复性
        manager = BlockManager(
            block_size=16,
            num_blocks=10,
            num_layers=2,
            num_kv_heads=4,
            head_dim=64,
            dtype=torch.float16,
            device="cpu",
            shuffle_blocks=True,
            shuffle_seed=42,
        )

        # 分配块应该是打散的，不是连续的 [0, 1, 2, ...]
        allocated = manager.allocate(10)
        assert len(allocated) == 10
        assert set(allocated) == set(range(10))  # 所有块都存在
        assert allocated != list(range(10))  # 但顺序不是连续的

        # 使用相同种子应该得到相同的顺序
        manager2 = BlockManager(
            block_size=16,
            num_blocks=10,
            num_layers=2,
            num_kv_heads=4,
            head_dim=64,
            dtype=torch.float16,
            device="cpu",
            shuffle_blocks=True,
            shuffle_seed=42,
        )
        allocated2 = manager2.allocate(10)
        assert allocated == allocated2  # 相同种子，相同顺序

    def test_shuffle_blocks_clear(self):
        """测试清空后重新打散."""
        manager = BlockManager(
            block_size=16,
            num_blocks=10,
            num_layers=2,
            num_kv_heads=4,
            head_dim=64,
            dtype=torch.float16,
            device="cpu",
            shuffle_blocks=True,
            shuffle_seed=42,
        )

        # 第一次分配
        allocated1 = manager.allocate(5)

        # 清空
        manager.clear()

        # 第二次分配应该得到相同的打散顺序（因为使用相同种子）
        allocated2 = manager.allocate(5)
        assert allocated1 == allocated2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
