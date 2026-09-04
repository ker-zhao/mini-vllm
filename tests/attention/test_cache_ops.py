"""Tests for KV cache operations."""

import pytest
import torch

from minillm.attention.cache_ops import read_kv_from_cache, write_kv_to_cache


class TestCacheOps:
    """Test KV cache read and write operations."""

    def test_write_kv_to_cache_single_block(self):
        """测试写入单个 block."""
        block_size = 16
        num_kv_heads = 8
        head_dim = 128

        # 创建 KV cache
        key_cache = torch.zeros(10, block_size, num_kv_heads, head_dim)
        value_cache = torch.zeros(10, block_size, num_kv_heads, head_dim)

        # 创建新的 K, V
        key = torch.randn(3, num_kv_heads, head_dim)
        value = torch.randn(3, num_kv_heads, head_dim)

        # slot_mapping: 写入 block 0 的前 3 个位置
        slot_mapping = torch.tensor([0, 1, 2])

        # 写入
        write_kv_to_cache(key, value, key_cache, value_cache, slot_mapping, block_size)

        # 验证
        assert torch.allclose(key_cache[0, 0], key[0])
        assert torch.allclose(key_cache[0, 1], key[1])
        assert torch.allclose(key_cache[0, 2], key[2])
        assert torch.allclose(value_cache[0, 0], value[0])
        assert torch.allclose(value_cache[0, 1], value[1])
        assert torch.allclose(value_cache[0, 2], value[2])

        # 其他位置应该仍然是 0
        assert torch.all(key_cache[0, 3:] == 0)
        assert torch.all(key_cache[1:] == 0)

    def test_write_kv_to_cache_multiple_blocks(self):
        """测试写入多个 blocks."""
        block_size = 16
        num_kv_heads = 4
        head_dim = 64

        key_cache = torch.zeros(10, block_size, num_kv_heads, head_dim)
        value_cache = torch.zeros(10, block_size, num_kv_heads, head_dim)

        # 5 个 tokens
        key = torch.randn(5, num_kv_heads, head_dim)
        value = torch.randn(5, num_kv_heads, head_dim)

        # slot_mapping: 跨越两个 blocks
        # block 0: 最后 2 个位置 (slot 14, 15)
        # block 1: 前 3 个位置 (slot 16, 17, 18)
        slot_mapping = torch.tensor([14, 15, 16, 17, 18])

        write_kv_to_cache(key, value, key_cache, value_cache, slot_mapping, block_size)

        # 验证 block 0
        assert torch.allclose(key_cache[0, 14], key[0])
        assert torch.allclose(key_cache[0, 15], key[1])

        # 验证 block 1
        assert torch.allclose(key_cache[1, 0], key[2])
        assert torch.allclose(key_cache[1, 1], key[3])
        assert torch.allclose(key_cache[1, 2], key[4])

    def test_write_kv_to_cache_non_contiguous_blocks(self):
        """测试写入非连续的 blocks."""
        block_size = 16
        num_kv_heads = 4
        head_dim = 64

        key_cache = torch.zeros(10, block_size, num_kv_heads, head_dim)
        value_cache = torch.zeros(10, block_size, num_kv_heads, head_dim)

        key = torch.randn(3, num_kv_heads, head_dim)
        value = torch.randn(3, num_kv_heads, head_dim)

        # 写入非连续的 blocks: block 3, 7, 9
        slot_mapping = torch.tensor(
            [
                3 * block_size,  # block 3, offset 0
                7 * block_size + 5,  # block 7, offset 5
                9 * block_size + 10,  # block 9, offset 10
            ]
        )

        write_kv_to_cache(key, value, key_cache, value_cache, slot_mapping, block_size)

        # 验证
        assert torch.allclose(key_cache[3, 0], key[0])
        assert torch.allclose(key_cache[7, 5], key[1])
        assert torch.allclose(key_cache[9, 10], key[2])

    def test_read_kv_from_cache_single_block(self):
        """测试从单个 block 读取."""
        block_size = 16
        num_kv_heads = 8
        head_dim = 128

        # 创建并填充 KV cache
        key_cache = torch.randn(10, block_size, num_kv_heads, head_dim)
        value_cache = torch.randn(10, block_size, num_kv_heads, head_dim)

        # block_table: 使用 block 3
        block_table = torch.tensor([3, -1, -1, -1, -1])
        context_len = 10  # 只使用 block 3 的前 10 个 tokens

        # 读取
        key, value = read_kv_from_cache(
            key_cache, value_cache, block_table, context_len, block_size
        )

        # 验证形状
        assert key.shape == (10, num_kv_heads, head_dim)
        assert value.shape == (10, num_kv_heads, head_dim)

        # 验证内容
        assert torch.allclose(key, key_cache[3, :10])
        assert torch.allclose(value, value_cache[3, :10])

    def test_read_kv_from_cache_multiple_blocks(self):
        """测试从多个 blocks 读取."""
        block_size = 16
        num_kv_heads = 4
        head_dim = 64

        key_cache = torch.randn(10, block_size, num_kv_heads, head_dim)
        value_cache = torch.randn(10, block_size, num_kv_heads, head_dim)

        # block_table: 使用 block 2, 5, 8
        block_table = torch.tensor([2, 5, 8, -1, -1])
        context_len = 35  # 3 个 blocks: 16 + 16 + 3

        key, value = read_kv_from_cache(
            key_cache, value_cache, block_table, context_len, block_size
        )

        # 验证形状
        assert key.shape == (35, num_kv_heads, head_dim)
        assert value.shape == (35, num_kv_heads, head_dim)

        # 验证内容
        # block 2: 全部 16 个 tokens
        assert torch.allclose(key[:16], key_cache[2, :16])
        # block 5: 全部 16 个 tokens
        assert torch.allclose(key[16:32], key_cache[5, :16])
        # block 8: 前 3 个 tokens
        assert torch.allclose(key[32:35], key_cache[8, :3])

    def test_read_kv_from_cache_full_blocks(self):
        """测试读取刚好填满的 blocks."""
        block_size = 16
        num_kv_heads = 4
        head_dim = 64

        key_cache = torch.randn(10, block_size, num_kv_heads, head_dim)
        value_cache = torch.randn(10, block_size, num_kv_heads, head_dim)

        # 刚好 2 个完整的 blocks
        block_table = torch.tensor([1, 3, -1, -1])
        context_len = 32

        key, value = read_kv_from_cache(
            key_cache, value_cache, block_table, context_len, block_size
        )

        assert key.shape == (32, num_kv_heads, head_dim)
        assert torch.allclose(key[:16], key_cache[1])
        assert torch.allclose(key[16:32], key_cache[3])

    def test_write_and_read_roundtrip(self):
        """测试写入后读取的往返."""
        block_size = 16
        num_kv_heads = 8
        head_dim = 128

        key_cache = torch.zeros(10, block_size, num_kv_heads, head_dim)
        value_cache = torch.zeros(10, block_size, num_kv_heads, head_dim)

        # 创建测试数据
        key = torch.randn(35, num_kv_heads, head_dim)
        value = torch.randn(35, num_kv_heads, head_dim)

        # 写入到 blocks 2, 5, 8
        # block 2: tokens 0-15 (slots 32-47)
        # block 5: tokens 16-31 (slots 80-95)
        # block 8: tokens 32-34 (slots 128-130)
        slot_mapping = torch.cat(
            [
                torch.arange(2 * block_size, 3 * block_size),  # block 2
                torch.arange(5 * block_size, 6 * block_size),  # block 5
                torch.arange(8 * block_size, 8 * block_size + 3),  # block 8 (部分)
            ]
        )

        write_kv_to_cache(key, value, key_cache, value_cache, slot_mapping, block_size)

        # 读取
        block_table = torch.tensor([2, 5, 8, -1, -1])
        key_read, value_read = read_kv_from_cache(
            key_cache, value_cache, block_table, 35, block_size
        )

        # 验证
        assert torch.allclose(key_read, key)
        assert torch.allclose(value_read, value)

    def test_edge_case_single_token(self):
        """测试单个 token 的边界情况."""
        block_size = 16
        num_kv_heads = 4
        head_dim = 64

        key_cache = torch.zeros(10, block_size, num_kv_heads, head_dim)
        value_cache = torch.zeros(10, block_size, num_kv_heads, head_dim)

        # 单个 token
        key = torch.randn(1, num_kv_heads, head_dim)
        value = torch.randn(1, num_kv_heads, head_dim)
        slot_mapping = torch.tensor([0])

        write_kv_to_cache(key, value, key_cache, value_cache, slot_mapping, block_size)

        # 读取
        block_table = torch.tensor([0, -1, -1])
        key_read, value_read = read_kv_from_cache(
            key_cache, value_cache, block_table, 1, block_size
        )

        assert key_read.shape == (1, num_kv_heads, head_dim)
        assert torch.allclose(key_read, key)

    def test_different_block_sizes(self):
        """测试不同的 block size."""
        for block_size in [8, 16, 32]:
            num_kv_heads = 4
            head_dim = 64

            key_cache = torch.zeros(10, block_size, num_kv_heads, head_dim)
            value_cache = torch.zeros(10, block_size, num_kv_heads, head_dim)

            # 测试跨块写入
            num_tokens = block_size + 5
            key = torch.randn(num_tokens, num_kv_heads, head_dim)
            value = torch.randn(num_tokens, num_kv_heads, head_dim)

            slot_mapping = torch.arange(num_tokens)
            write_kv_to_cache(key, value, key_cache, value_cache, slot_mapping, block_size)

            # 读取验证
            block_table = torch.tensor([0, 1, -1])
            key_read, value_read = read_kv_from_cache(
                key_cache, value_cache, block_table, num_tokens, block_size
            )

            assert torch.allclose(key_read, key)
            assert torch.allclose(value_read, value)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
