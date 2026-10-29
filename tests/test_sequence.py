"""测试增强的 Sequence"""

import torch

from minillm.attention.block_table import BlockTable
from minillm.sequence import Sequence


def test_sequence_creation():
    """测试 Sequence 创建"""
    prompt_ids = torch.tensor([1, 2, 3, 4, 5])
    seq = Sequence(request_id="test-id", prompt_token_ids=prompt_ids)

    assert seq.request_id == "test-id"
    assert torch.equal(seq.prompt_token_ids, prompt_ids)
    assert len(seq.generated_token_ids) == 0
    assert seq.num_computed_tokens == 0
    assert not seq.finished


def test_sequence_properties():
    """测试 Sequence 属性"""
    prompt_ids = torch.tensor([1, 2, 3, 4, 5])
    seq = Sequence(request_id="test-id", prompt_token_ids=prompt_ids)

    assert seq.num_prompt_tokens == 5
    assert seq.num_generated_tokens == 0
    assert seq.num_total_tokens == 5

    # 添加生成的 tokens
    seq.add_token(6, -0.5)
    seq.add_token(7, -0.3)

    assert seq.num_prompt_tokens == 5
    assert seq.num_generated_tokens == 2
    assert seq.num_total_tokens == 7


def test_sequence_is_prefill():
    """测试 is_prefill 属性"""
    prompt_ids = torch.tensor([1, 2, 3, 4, 5])
    seq = Sequence(
        request_id="test-id",
        prompt_token_ids=prompt_ids,
        num_computed_tokens=0,
    )

    assert seq.is_prefill is True

    seq.num_computed_tokens = 3
    assert seq.is_prefill is True

    seq.num_computed_tokens = 5
    assert seq.is_prefill is False

    seq.num_computed_tokens = 7
    assert seq.is_prefill is False


def test_sequence_add_token():
    """测试添加 token"""
    prompt_ids = torch.tensor([1, 2, 3])
    seq = Sequence(request_id="test-id", prompt_token_ids=prompt_ids)

    seq.add_token(4, -1.5)
    assert seq.generated_token_ids == [4]
    assert seq.logprobs == [-1.5]
    assert seq.num_generated_tokens == 1

    seq.add_token(5, -0.8)
    assert seq.generated_token_ids == [4, 5]
    assert seq.logprobs == [-1.5, -0.8]
    assert seq.num_generated_tokens == 2


def test_sequence_all_token_ids():
    """测试 all_token_ids 属性"""
    prompt_ids = torch.tensor([1, 2, 3])
    seq = Sequence(request_id="test-id", prompt_token_ids=prompt_ids)

    # 只有 prompt
    all_ids = seq.all_token_ids
    assert torch.equal(all_ids, torch.tensor([1, 2, 3]))

    # 添加生成的 tokens
    seq.add_token(4, -1.0)
    seq.add_token(5, -1.0)
    all_ids = seq.all_token_ids
    assert torch.equal(all_ids, torch.tensor([1, 2, 3, 4, 5]))


def test_sequence_mark_finished():
    """测试标记完成"""
    prompt_ids = torch.tensor([1, 2, 3])
    seq = Sequence(request_id="test-id", prompt_token_ids=prompt_ids)

    assert not seq.finished
    assert seq.finish_reason is None

    seq.mark_finished("max_tokens")
    assert seq.finished
    assert seq.finish_reason == "max_tokens"


def test_sequence_with_kv_cache():
    """测试带 KV Cache 的 Sequence"""
    prompt_ids = torch.tensor([1, 2, 3])
    kv_cache = [
        (torch.randn(1, 8, 3, 64), torch.randn(1, 8, 3, 64)),
        (torch.randn(1, 8, 3, 64), torch.randn(1, 8, 3, 64)),
    ]

    seq = Sequence(
        request_id="test-id",
        prompt_token_ids=prompt_ids,
        past_key_values=kv_cache,
    )

    assert seq.past_key_values is not None
    assert len(seq.past_key_values) == 2


def test_sequence_with_block_table():
    """测试带 block table 的 Sequence（用于 Paged Attention）"""
    prompt_ids = torch.tensor([1, 2, 3, 4, 5])
    seq = Sequence(request_id="test-id", prompt_token_ids=prompt_ids)

    # 初始时没有 block table
    assert seq.block_table is None

    # 添加 block table
    block_table = BlockTable(block_size=16)
    block_table.append_blocks([0, 1, 2])
    seq.block_table = block_table

    assert seq.block_table is not None
    assert seq.block_table.num_blocks() == 3
    assert seq.block_table.block_size == 16
