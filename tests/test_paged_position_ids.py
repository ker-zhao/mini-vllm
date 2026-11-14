"""PagedAttention position_ids 与 Engine 上下文上限的快测试（不加载真实模型）。"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from minivllm.engine import Engine
from minivllm.models.qwen.attention import build_paged_position_ids
from minivllm.scheduler import SchedulerConfig


def reference_positions(cu_seqlens: list[int], context_lens: list[int]) -> list[int]:
    positions = []
    for index, context_len in enumerate(context_lens):
        length = cu_seqlens[index + 1] - cu_seqlens[index]
        positions.extend(range(context_len, context_len + length))
    return positions


@pytest.mark.parametrize(
    ("cu_seqlens", "context_lens"),
    [
        ([0, 1], [5]),
        ([0, 1, 2], [10, 20]),
        ([0, 1, 4, 7], [5, 0, 3]),
        ([0, 3, 5, 9, 10], [0, 0, 7, 12]),
    ],
)
def test_build_paged_position_ids_matches_reference(
    cu_seqlens: list[int], context_lens: list[int]
) -> None:
    cu = torch.tensor(cu_seqlens, dtype=torch.int32)
    context = torch.tensor(context_lens, dtype=torch.int32)
    expected = torch.tensor(reference_positions(cu_seqlens, context_lens), dtype=torch.int64)
    actual = build_paged_position_ids(cu, context, expected.numel())
    assert torch.equal(actual, expected)


class _PagedDummyModel(nn.Module):
    supports_paged_attention = True

    def __init__(self, max_position_embeddings: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))
        self.config = SimpleNamespace(max_position_embeddings=max_position_embeddings)


def test_engine_rejects_context_longer_than_position_table() -> None:
    model = _PagedDummyModel(max_position_embeddings=8)
    with pytest.raises(ValueError, match="max_model_len"):
        Engine(
            model,
            scheduler_config=SchedulerConfig(max_model_len=16),
            model_config=model.config,
        )
