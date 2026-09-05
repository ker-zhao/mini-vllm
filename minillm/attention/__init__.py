"""Paged Attention implementation for efficient KV cache management."""

from collections.abc import Callable

import torch

from minillm.attention.block_manager import BlockManager
from minillm.attention.block_table import BlockTable
from minillm.attention.paged_attention import paged_attention_naive

# 尝试导入 Triton 版本
try:
    from minillm.attention.paged_attention_unified import (
        paged_attention_triton_unified,
    )

    TRITON_AVAILABLE = True
    # 如果 Triton 可用，使用 unified attention 作为默认实现
    paged_attention: Callable[..., torch.Tensor] = paged_attention_triton_unified
except ImportError:
    # Triton 不可用，回退到 naive 实现
    paged_attention = paged_attention_naive
    TRITON_AVAILABLE = False

__all__ = [
    "BlockTable",
    "BlockManager",
    "paged_attention_naive",
    "paged_attention",
]

# 如果 Triton 可用，也导出 Triton 版本
if TRITON_AVAILABLE:
    __all__.extend(["paged_attention_triton_unified", "TRITON_AVAILABLE"])
