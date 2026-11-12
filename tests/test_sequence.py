"""测试 Sequence：一次调度的可变状态。"""

import torch

from minivllm.attention.block_table import BlockTable
from minivllm.sequence import (
    FINISH_EOS,
    FINISH_MAX_TOKENS,
    FINISH_STOP,
    GenerationRequest,
    Sequence,
)


def make_sequence(prompt_len: int = 5, **request_kwards) -> Sequence:
    """构造一个指向全零 prompt 的序列。"""
    request = GenerationRequest(
        prompt="p",
        prompt_token_ids=torch.arange(prompt_len),
        **request_kwards,
    )
    return Sequence(request=request)


def test_request_id_and_prompt_come_from_request():
    """request_id / prompt_token_ids 从 request 转发，不另存副本"""
    request = GenerationRequest(
        prompt="hello", prompt_token_ids=torch.tensor([1, 2, 3]), request_id="abc"
    )
    seq = Sequence(request=request)

    assert seq.request_id == "abc"
    assert torch.equal(seq.prompt_token_ids, torch.tensor([1, 2, 3]))
    assert seq.num_prompt_tokens == 3


def test_sequence_properties():
    """count 类属性随 token 增加而更新"""
    seq = make_sequence(prompt_len=5)

    assert seq.num_generated_tokens == 0
    assert seq.num_total_tokens == 5

    seq.add_token(6, -0.5)
    seq.add_token(7, -0.3)

    assert seq.num_generated_tokens == 2
    assert seq.num_total_tokens == 7
    assert seq.logprobs == [-0.5, -0.3]


def test_is_prefill_tracks_num_computed_tokens():
    """num_computed_tokens 是判断 prefill/decode 的唯一依据"""
    seq = make_sequence(prompt_len=5)
    assert seq.is_prefill

    seq.num_computed_tokens = 3
    assert seq.is_prefill

    seq.num_computed_tokens = 5
    assert not seq.is_prefill


def test_all_token_ids():
    """prompt + generated 的拼接"""
    seq = make_sequence(prompt_len=3)

    assert torch.equal(seq.all_token_ids, torch.tensor([0, 1, 2]))

    seq.add_token(4, -1.0)
    seq.add_token(5, -1.0)
    assert torch.equal(seq.all_token_ids, torch.tensor([0, 1, 2, 4, 5]))


def test_mark_finished():
    """finished 由 finish_reason 推导"""
    seq = make_sequence()
    assert not seq.finished

    seq.mark_finished(FINISH_MAX_TOKENS)
    assert seq.finished
    assert seq.finish_reason == "max_tokens"


def test_should_stop_eos_wins():
    """EOS 判断优先于长度限制"""
    seq = make_sequence(prompt_len=3, max_tokens=1)
    seq.add_token(7, -0.1)

    assert seq.should_stop(7, eos_token_id=7, max_model_len=2048) == FINISH_EOS


def test_should_stop_by_max_tokens():
    seq = make_sequence(prompt_len=3, max_tokens=2)
    seq.add_token(1, -0.1)
    seq.add_token(2, -0.1)

    assert seq.should_stop(2, eos_token_id=None, max_model_len=2048) == FINISH_MAX_TOKENS


def test_should_stop_by_stop_sequence():
    """命中 stop 序列时记录 stop_token_len（这些 token 不进入文本输出）"""
    request = GenerationRequest(
        prompt="p",
        prompt_token_ids=torch.arange(3),
        stop_sequences=[[9]],
    )
    seq = Sequence(request=request)
    seq.add_token(9, -0.1)

    assert seq.should_stop(9, eos_token_id=None, max_model_len=2048) == FINISH_STOP
    assert seq.stop_token_len == 1
    assert seq.num_generated_tokens == 1
    assert seq.output_token_ids == []


def test_should_stop_by_max_model_len():
    seq = make_sequence(prompt_len=4, max_tokens=100)
    seq.add_token(1, -0.1)

    assert seq.should_stop(1, eos_token_id=None, max_model_len=5) == "length"


def test_should_stop_returns_none_when_continuing():
    seq = make_sequence(prompt_len=3, max_tokens=10)
    seq.add_token(1, -0.1)

    assert seq.should_stop(1, eos_token_id=None, max_model_len=2048) is None


def test_sequence_with_kv_cache():
    """传统 KV cache 路径：每层一对 tensor"""
    kv_cache = [
        (torch.randn(1, 8, 3, 64), torch.randn(1, 8, 3, 64)),
        (torch.randn(1, 8, 3, 64), torch.randn(1, 8, 3, 64)),
    ]
    seq = make_sequence(prompt_len=3)
    seq.past_key_values = kv_cache

    assert seq.past_key_values is not None
    assert len(seq.past_key_values) == 2


def test_sequence_with_block_table():
    """PagedAttention 路径：序列只持有逻辑→物理映射"""
    seq = make_sequence(prompt_len=5)
    assert seq.block_table is None

    block_table = BlockTable(block_size=16)
    block_table.append_blocks([0, 1, 2])
    seq.block_table = block_table

    assert seq.block_table.num_blocks == 3
    assert seq.block_table.block_size == 16
