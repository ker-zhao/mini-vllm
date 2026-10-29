"""tests/attention 的公共工具。"""

import torch


def make_cu_seqlens(batch_size: int, num_tokens_per_seq: list[int], device) -> torch.Tensor:
    """构造 cu_seqlens：第 i 个序列的 token 在展开 batch 里的起始下标。"""
    cu_seqlens = torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
    for i in range(batch_size):
        cu_seqlens[i + 1] = cu_seqlens[i] + num_tokens_per_seq[i]
    return cu_seqlens
