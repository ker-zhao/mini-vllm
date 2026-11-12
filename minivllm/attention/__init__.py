"""Paged Attention：分块的 KV cache 与注意力计算。

四个正交概念，分别一个文件：

- :mod:`block_table`  —— 单个序列的逻辑块 → 物理块映射（纯数据）
- :mod:`block_manager`—— 物理 KV 池：分配、释放、扩容
- :mod:`paged_attention_naive` —— PyTorch 参考实现（可读性优先，CPU 可跑）
- :mod:`paged_attention_triton`—— Triton 内核（性能优先，生产路径）

``paged_attention`` 是模型层调用的统一入口，当前指向 Triton 实现。
"""

from collections.abc import Callable

import torch

from minivllm.attention.block_manager import BlockManager
from minivllm.attention.block_table import BlockTable
from minivllm.attention.paged_attention_naive import paged_attention_naive
from minivllm.attention.paged_attention_triton import paged_attention_triton

paged_attention: Callable[..., torch.Tensor] = paged_attention_triton

__all__ = [
    "BlockManager",
    "BlockTable",
    "paged_attention",
    "paged_attention_naive",
    "paged_attention_triton",
]
