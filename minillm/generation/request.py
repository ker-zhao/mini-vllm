"""Generation request data structure."""

import time
import uuid
from dataclasses import dataclass, field
from enum import StrEnum

import torch


class RequestStatus(StrEnum):
    """请求状态"""

    WAITING = "waiting"  # 等待调度
    RUNNING = "running"  # 正在处理
    FINISHED = "finished"  # 已完成
    ABORTED = "aborted"  # 已中止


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
        stop_sequences: 停止 token 序列列表
        request_id: 请求唯一标识
        status: 请求状态
        arrival_time: 请求到达时间（用于调度）
        priority: 请求优先级（越小越高优先级）
        num_computed_tokens: 已计算的 token 数（用于 continuous batching）
    """

    prompt: str
    prompt_token_ids: torch.Tensor | None = None
    max_tokens: int = 100
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    stop_sequences: list[list[int]] | None = field(default=None)
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    status: RequestStatus = RequestStatus.WAITING
    arrival_time: float = field(default_factory=time.time)
    priority: int = 0
    num_computed_tokens: int = 0

    def __lt__(self, other: "GenerationRequest") -> bool:
        """用于优先队列排序：先按优先级，再按到达时间"""
        if self.priority != other.priority:
            return self.priority < other.priority
        return self.arrival_time < other.arrival_time

    @property
    def num_prompt_tokens(self) -> int:
        """Prompt token 数量"""
        if self.prompt_token_ids is None:
            return 0
        return len(self.prompt_token_ids)

    @property
    def is_prefill(self) -> bool:
        """是否处于 prefill 阶段（还未计算完 prompt）"""
        return self.num_computed_tokens < self.num_prompt_tokens

    def matched_stop_length(self, generated_token_ids: list[int]) -> int:
        """检查生成序列的尾部是否匹配某个停止序列

        Args:
            generated_token_ids: 已生成的 token（含刚生成的那个）

        Returns:
            匹配到的停止序列长度；0 表示未命中。多个序列同时命中时取最长的。
        """
        if not self.stop_sequences:
            return 0

        best = 0
        for stop in self.stop_sequences:
            n = len(stop)
            if n > best and len(generated_token_ids) >= n and generated_token_ids[-n:] == stop:
                best = n
        return best
