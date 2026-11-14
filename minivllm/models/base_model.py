from abc import ABC, abstractmethod
from collections.abc import Generator
from typing import Protocol

import torch
import torch.nn as nn

# 每层 KV cache 的统一格式：full_attention 层为 (key, value)，
# 线性注意力层（如 Qwen3.5 GDN）为 (conv_state, recurrent_state)
LayerCache = tuple[torch.Tensor, torch.Tensor]
PastKeyValues = list[LayerCache]


class BaseModel(nn.Module, ABC):
    """模型基类"""

    # 模型是否支持 PagedAttention。不支持的模型（如含线性注意力层的 Qwen3.5）
    # 会被 Engine 自动降级为传统连续 KV cache。
    supports_paged_attention: bool = True

    @abstractmethod
    def load_weights(
        self, weights_iterator: Generator[tuple[str, torch.Tensor], None, None]
    ) -> set[str]:
        """
        加载权重（子类必须实现）

        Args:
            weights_iterator: 权重迭代器，yield (name, tensor)

        Returns:
            已加载的参数名称集合
        """
        raise NotImplementedError

    @abstractmethod
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: PastKeyValues | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, PastKeyValues | None]:
        """传统连续 KV cache 的前向传播（子类必须实现）。

        子类可以在这些参数之外追加自己的关键字参数（如 Qwen3.5 的 position_ids）。

        Returns:
            (logits, new_past_key_values)
        """
        raise NotImplementedError


class SupportsPagedForward(Protocol):
    """支持 PagedAttention 的模型所满足的调用签名。

    `ModelRunner` 只在模型声明 `supports_paged_attention` 时才走这条路径，
    此时它的 `forward` 额外接受分页所需的四个张量。
    """

    def __call__(
        self,
        input_ids: torch.Tensor,
        *,
        past_key_values: PastKeyValues | None = None,
        block_tables: torch.Tensor,
        context_lens: torch.Tensor,
        cu_seqlens: torch.Tensor,
        use_cache: bool = False,
        last_token_logits: bool = False,
        decode_query_count: int | None = None,
        max_prefill_query_len: int | None = None,
    ) -> tuple[torch.Tensor, PastKeyValues | None]: ...
