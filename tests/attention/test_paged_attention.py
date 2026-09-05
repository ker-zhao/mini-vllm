"""Tests for paged attention implementation."""

import pytest
import torch

from minillm.attention.paged_attention import paged_attention_naive


def reference_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
    num_kv_groups: int = 1,
    is_decode: bool = False,
) -> torch.Tensor:
    """
    参考实现：标准的 scaled dot-product attention.

    Args:
        query: [num_tokens, num_heads, head_dim]
        key: [num_tokens, num_kv_heads, head_dim]
        value: [num_tokens, num_kv_heads, head_dim]
        scale: attention scale factor
        num_kv_groups: 每个 KV head 对应多少个 Q heads (用于 GQA)
        is_decode: 是否是 decode 场景（单token query可以attend所有历史）

    Returns:
        output: [num_tokens, num_heads, head_dim]
    """
    # GQA: 重复 KV heads
    if num_kv_groups > 1:
        # [num_tokens, num_kv_heads, head_dim] -> [num_tokens, num_heads, head_dim]
        key = key.repeat_interleave(num_kv_groups, dim=1)
        value = value.repeat_interleave(num_kv_groups, dim=1)

    # 计算 attention
    # Q: [num_tokens, num_heads, head_dim]
    # K: [num_tokens, num_heads, head_dim]
    # V: [num_tokens, num_heads, head_dim]

    # 使用 PyTorch 的标准实现
    # 需要转换为 [batch=1, num_heads, seq_len, head_dim] 格式
    q = query.transpose(0, 1).unsqueeze(0)  # [1, num_heads, num_tokens, head_dim]
    k = key.transpose(0, 1).unsqueeze(0)
    v = value.transpose(0, 1).unsqueeze(0)

    # Decode场景不使用causal mask（新token可以attend所有历史）
    # Prefill场景使用causal mask
    output = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, scale=scale, is_causal=(not is_decode)
    )

    # 转回 [num_tokens, num_heads, head_dim]
    return output.squeeze(0).transpose(0, 1)


class TestPagedAttentionNaive:
    """测试 paged_attention_naive 实现."""

    @pytest.fixture
    def device(self):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def test_single_sequence_decode(self, device):
        """测试单个序列的 decode 场景（query_len=1）."""
        # 参数
        block_size = 16
        num_blocks = 4
        num_heads = 8
        num_kv_heads = 4
        head_dim = 128
        context_len = 50  # 跨多个 blocks
        num_kv_groups = num_heads // num_kv_heads
        scale = head_dim**-0.5

        # 创建 KV cache
        key_cache = torch.randn(
            num_blocks, block_size, num_kv_heads, head_dim, dtype=torch.float32, device=device
        )
        value_cache = torch.randn(
            num_blocks, block_size, num_kv_heads, head_dim, dtype=torch.float32, device=device
        )

        # Block table: 使用前 4 个 blocks
        block_tables = torch.tensor([[0, 1, 2, 3]], dtype=torch.long, device=device)
        context_lens = torch.tensor([context_len], dtype=torch.long, device=device)

        # Query (decode: 只有 1 个 token)
        query = torch.randn(1, num_heads, head_dim, dtype=torch.float32, device=device)

        # 新的 K, V (decode: 也只有 1 个 token)
        new_key = torch.randn(1, num_kv_heads, head_dim, dtype=torch.float32, device=device)
        new_value = torch.randn(1, num_kv_heads, head_dim, dtype=torch.float32, device=device)

        # Slot mapping: 写入位置为 context_len (下一个位置)
        slot_mapping = torch.tensor([context_len], dtype=torch.long, device=device)

        # Paged attention 输出
        output_paged = paged_attention_naive(
            query=query,
            key=new_key,
            value=new_value,
            key_cache=key_cache,
            value_cache=value_cache,
            block_tables=block_tables,
            context_lens=context_lens,
            slot_mapping=slot_mapping,
            block_size=block_size,
            scale=scale,
            num_kv_groups=num_kv_groups,
        )

        # 参考实现：手动收集完整的 K, V
        # 1. 先从 cache 读取历史 K, V
        full_key_list = []
        full_value_list = []
        num_blocks_needed = (context_len + block_size - 1) // block_size

        for block_idx in range(num_blocks_needed):
            physical_block_id = block_tables[0, block_idx].item()
            block_start = block_idx * block_size
            block_end = min(block_start + block_size, context_len)
            tokens_in_block = block_end - block_start

            full_key_list.append(key_cache[physical_block_id, :tokens_in_block])
            full_value_list.append(value_cache[physical_block_id, :tokens_in_block])

        # 2. 拼接历史 + 新的 K, V
        full_key = torch.cat(
            full_key_list + [new_key], dim=0
        )  # [context_len+1, num_kv_heads, head_dim]
        full_value = torch.cat(full_value_list + [new_value], dim=0)

        # 3. 计算参考 attention (decode场景：单个query可以attend所有历史)
        output_ref = reference_attention(
            query, full_key, full_value, scale, num_kv_groups, is_decode=True
        )

        # 验证
        assert output_paged.shape == output_ref.shape
        assert torch.allclose(
            output_paged, output_ref, atol=1e-3, rtol=1e-3
        ), f"Max diff: {(output_paged - output_ref).abs().max().item()}"

    def test_single_sequence_prefill(self, device):
        """测试单个序列的 prefill 场景（query_len > 1）."""
        # 参数
        block_size = 16
        num_blocks = 4
        num_heads = 8
        num_kv_heads = 4
        head_dim = 64
        query_len = 10  # prefill 多个 tokens
        num_kv_groups = num_heads // num_kv_heads
        scale = head_dim**-0.5

        # 创建空的 KV cache (prefill 阶段，cache 是空的)
        key_cache = torch.zeros(
            num_blocks, block_size, num_kv_heads, head_dim, dtype=torch.float32, device=device
        )
        value_cache = torch.zeros(
            num_blocks, block_size, num_kv_heads, head_dim, dtype=torch.float32, device=device
        )

        # Block table
        block_tables = torch.tensor([[0, 1, 2, 3]], dtype=torch.long, device=device)
        context_lens = torch.tensor([0], dtype=torch.long, device=device)  # 初始为 0

        # Query, Key, Value (prefill: query_len 个 tokens)
        query = torch.randn(query_len, num_heads, head_dim, dtype=torch.float32, device=device)
        new_key = torch.randn(query_len, num_kv_heads, head_dim, dtype=torch.float32, device=device)
        new_value = torch.randn(
            query_len, num_kv_heads, head_dim, dtype=torch.float32, device=device
        )

        # Slot mapping: 写入前 query_len 个位置
        slot_mapping = torch.arange(query_len, dtype=torch.long, device=device)

        # Paged attention 输出
        output_paged = paged_attention_naive(
            query=query,
            key=new_key,
            value=new_value,
            key_cache=key_cache,
            value_cache=value_cache,
            block_tables=block_tables,
            context_lens=context_lens,
            slot_mapping=slot_mapping,
            block_size=block_size,
            scale=scale,
            num_kv_groups=num_kv_groups,
        )

        # 参考实现：直接用新的 K, V 计算（因为 cache 是空的）
        output_ref = reference_attention(query, new_key, new_value, scale, num_kv_groups)

        # 验证
        assert output_paged.shape == output_ref.shape
        assert torch.allclose(
            output_paged, output_ref, atol=1e-3, rtol=1e-3
        ), f"Max diff: {(output_paged - output_ref).abs().max().item()}"

    def test_batch_sequences(self, device):
        """测试批量处理多个序列."""
        # 参数
        block_size = 8
        num_blocks = 10
        num_heads = 4
        num_kv_heads = 2
        head_dim = 64
        batch_size = 3
        num_kv_groups = num_heads // num_kv_heads
        scale = head_dim**-0.5

        # 不同序列有不同的 context_len
        context_lens = torch.tensor([10, 15, 8], dtype=torch.long, device=device)

        # 创建 KV cache
        key_cache = torch.randn(
            num_blocks, block_size, num_kv_heads, head_dim, dtype=torch.float32, device=device
        )
        value_cache = torch.randn(
            num_blocks, block_size, num_kv_heads, head_dim, dtype=torch.float32, device=device
        )

        # Block tables (每个序列使用不同的 blocks)
        block_tables = torch.tensor(
            [
                [0, 1, 9, 9],  # seq 0: 使用 block 0, 1
                [2, 3, 4, 9],  # seq 1: 使用 block 2, 3
                [5, 6, 9, 9],  # seq 2: 使用 block 5, 6
            ],
            dtype=torch.long,
            device=device,
        )

        # Query (每个序列 1 个 token, decode 场景)
        query = torch.randn(batch_size, num_heads, head_dim, dtype=torch.float32, device=device)
        new_key = torch.randn(
            batch_size, num_kv_heads, head_dim, dtype=torch.float32, device=device
        )
        new_value = torch.randn(
            batch_size, num_kv_heads, head_dim, dtype=torch.float32, device=device
        )

        # Slot mapping (物理 slot ID = physical_block * block_size + offset)
        slot_mapping = []
        for batch_idx in range(batch_size):
            context_len = context_lens[batch_idx].item()
            # 新 token 的逻辑位置
            logical_pos = context_len
            # 计算逻辑 block 和 offset
            logical_block = logical_pos // block_size
            offset_in_block = logical_pos % block_size
            # 获取物理 block
            physical_block = block_tables[batch_idx, logical_block].item()
            # 计算物理 slot
            physical_slot = physical_block * block_size + offset_in_block
            slot_mapping.append(physical_slot)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.long, device=device)

        # Paged attention 输出
        output_paged = paged_attention_naive(
            query=query,
            key=new_key,
            value=new_value,
            key_cache=key_cache,
            value_cache=value_cache,
            block_tables=block_tables,
            context_lens=context_lens,
            slot_mapping=slot_mapping,
            block_size=block_size,
            scale=scale,
            num_kv_groups=num_kv_groups,
        )

        # 逐个序列计算参考输出
        outputs_ref = []
        for batch_idx in range(batch_size):
            context_len = context_lens[batch_idx].item()
            num_blocks_needed = (context_len + block_size - 1) // block_size

            # 收集历史 K, V
            full_key_list = []
            full_value_list = []
            for block_idx in range(num_blocks_needed):
                physical_block_id = block_tables[batch_idx, block_idx].item()
                block_start = block_idx * block_size
                block_end = min(block_start + block_size, context_len)
                tokens_in_block = block_end - block_start

                full_key_list.append(key_cache[physical_block_id, :tokens_in_block])
                full_value_list.append(value_cache[physical_block_id, :tokens_in_block])

            # 拼接 + 新 K, V
            full_key = torch.cat(full_key_list + [new_key[batch_idx : batch_idx + 1]], dim=0)
            full_value = torch.cat(full_value_list + [new_value[batch_idx : batch_idx + 1]], dim=0)

            # 计算 attention (decode场景)
            output_ref = reference_attention(
                query[batch_idx : batch_idx + 1],
                full_key,
                full_value,
                scale,
                num_kv_groups,
                is_decode=True,
            )
            outputs_ref.append(output_ref)

        output_ref = torch.cat(outputs_ref, dim=0)

        # 验证
        assert output_paged.shape == output_ref.shape
        assert torch.allclose(
            output_paged, output_ref, atol=1e-3, rtol=1e-3
        ), f"Max diff: {(output_paged - output_ref).abs().max().item()}"

    def test_no_gqa(self, device):
        """测试不使用 GQA 的情况（num_heads == num_kv_heads）."""
        # 参数
        block_size = 16
        num_blocks = 2
        num_heads = 8
        num_kv_heads = 8  # 相同
        head_dim = 64
        context_len = 20
        num_kv_groups = 1
        scale = head_dim**-0.5

        # 创建 KV cache
        key_cache = torch.randn(
            num_blocks, block_size, num_kv_heads, head_dim, dtype=torch.float32, device=device
        )
        value_cache = torch.randn(
            num_blocks, block_size, num_kv_heads, head_dim, dtype=torch.float32, device=device
        )

        block_tables = torch.tensor([[0, 1]], dtype=torch.long, device=device)
        context_lens = torch.tensor([context_len], dtype=torch.long, device=device)

        query = torch.randn(1, num_heads, head_dim, dtype=torch.float32, device=device)
        new_key = torch.randn(1, num_kv_heads, head_dim, dtype=torch.float32, device=device)
        new_value = torch.randn(1, num_kv_heads, head_dim, dtype=torch.float32, device=device)

        slot_mapping = torch.tensor([context_len], dtype=torch.long, device=device)

        # Paged attention
        output_paged = paged_attention_naive(
            query=query,
            key=new_key,
            value=new_value,
            key_cache=key_cache,
            value_cache=value_cache,
            block_tables=block_tables,
            context_lens=context_lens,
            slot_mapping=slot_mapping,
            block_size=block_size,
            scale=scale,
            num_kv_groups=num_kv_groups,
        )

        # 参考实现
        full_key_list = []
        full_value_list = []
        num_blocks_needed = (context_len + block_size - 1) // block_size

        for block_idx in range(num_blocks_needed):
            physical_block_id = block_tables[0, block_idx].item()
            block_start = block_idx * block_size
            block_end = min(block_start + block_size, context_len)
            tokens_in_block = block_end - block_start

            full_key_list.append(key_cache[physical_block_id, :tokens_in_block])
            full_value_list.append(value_cache[physical_block_id, :tokens_in_block])

        full_key = torch.cat(full_key_list + [new_key], dim=0)
        full_value = torch.cat(full_value_list + [new_value], dim=0)

        output_ref = reference_attention(
            query, full_key, full_value, scale, num_kv_groups, is_decode=True
        )

        # 验证
        assert output_paged.shape == output_ref.shape
        assert torch.allclose(
            output_paged, output_ref, atol=1e-3, rtol=1e-3
        ), f"Max diff: {(output_paged - output_ref).abs().max().item()}"
