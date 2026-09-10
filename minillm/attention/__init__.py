"""Paged Attention implementation for efficient KV cache management."""

from collections.abc import Callable

import torch

from minillm.attention.block_manager import BlockManager
from minillm.attention.block_table import BlockTable
from minillm.attention.paged_attention_naive import paged_attention_naive
from minillm.attention.paged_attention_triton import paged_attention_triton
from minillm.attention.paged_attention_unified import (
    paged_attention_triton_unified,
)

# 使用 paged_attention_triton 作为默认实现（修复 decode bug）
paged_attention: Callable[..., torch.Tensor] = paged_attention_triton

__all__ = [
    "BlockTable",
    "BlockManager",
    "paged_attention_naive",
    "paged_attention",
    "paged_attention_triton",
    "paged_attention_triton_unified",
]
