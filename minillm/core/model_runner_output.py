"""Model runner output data structures."""

from dataclasses import dataclass

from minillm.models.base_model import PastKeyValues


@dataclass
class ModelRunnerOutput:
    """
    ModelRunner 执行结果

    Attributes:
        sampled_token_ids: 每个请求采样的 token ID
            格式: {request_id: token_id}
        logprobs: 每个请求的 log 概率
            格式: {request_id: logprob}
        kv_caches: 更新后的 KV Cache（按请求）
            格式: {request_id: past_key_values}
            为未来的 block manager 预留灵活性
    """

    sampled_token_ids: dict[str, int]
    logprobs: dict[str, float]
    kv_caches: dict[str, PastKeyValues] | None = None

    def __post_init__(self):
        if self.kv_caches is None:
            self.kv_caches = {}

    @property
    def num_requests(self) -> int:
        """处理的请求数量"""
        return len(self.sampled_token_ids)
