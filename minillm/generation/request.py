"""Generation request data structure."""

import uuid
from dataclasses import dataclass, field

import torch


@dataclass
class GenerationRequest:
    """
    单个生成请求

    Attributes:
        prompt: 输入文本
        prompt_token_ids: 输入 token IDs
        max_tokens: 最大生成 token 数
        temperature: 采样温度 (0.0 = greedy)
        top_p: nucleus sampling 参数
        top_k: top-k sampling 参数
        stop_tokens: 停止 token 列表
        request_id: 请求唯一标识
    """

    prompt: str
    prompt_token_ids: torch.Tensor | None = None
    max_tokens: int = 100
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    stop_tokens: list[int] | None = field(default=None)
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
