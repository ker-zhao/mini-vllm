"""Scheduler output data structures."""

from dataclasses import dataclass


@dataclass
class ScheduledRequest:
    """
    单个被调度的请求

    Attributes:
        request_id: 请求 ID
        num_tokens: 本次调度要处理的 token 数
            - Prefill: prompt 的一部分或全部
            - Decode: 通常为 1（生成单个 token）
    """

    request_id: str
    num_tokens: int


@dataclass
class SchedulerOutput:
    """
    调度器输出

    包含本轮调度的请求信息

    Attributes:
        scheduled_requests: 被调度的请求列表
        num_prefill_tokens: Prefill 阶段的总 token 数
        num_decode_tokens: Decode 阶段的总 token 数
        ignored_requests: 本轮未被调度的 waiting 请求（因资源限制）
        finished_request_ids: 本轮完成的请求 ID 列表
    """

    scheduled_requests: list[ScheduledRequest]
    num_prefill_tokens: int = 0
    num_decode_tokens: int = 0
    ignored_requests: list[str] = None
    finished_request_ids: list[str] = None

    def __post_init__(self):
        if self.ignored_requests is None:
            self.ignored_requests = []
        if self.finished_request_ids is None:
            self.finished_request_ids = []

    @property
    def num_scheduled_requests(self) -> int:
        """被调度的请求数量"""
        return len(self.scheduled_requests)

    @property
    def num_total_tokens(self) -> int:
        """总 token 数"""
        return self.num_prefill_tokens + self.num_decode_tokens

    @property
    def is_empty(self) -> bool:
        """是否为空调度（没有请求被调度）"""
        return len(self.scheduled_requests) == 0
