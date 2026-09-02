"""Sequence state for text generation."""

from dataclasses import dataclass, field

import torch


@dataclass
class Sequence:
    """
    生成序列的状态

    Attributes:
        request_id: 关联的请求 ID
        prompt_token_ids: 原始 prompt tokens
        generated_token_ids: 已生成的 tokens
        logprobs: 每个 token 的 log 概率
        finished: 是否完成生成
        finish_reason: 完成原因 (max_tokens/stop_token/eos)
        past_key_values: KV Cache，每层的 (key, value) tuple
        num_computed_tokens: 已计算的 token 数（包括 prompt）
    """

    request_id: str
    prompt_token_ids: torch.Tensor
    generated_token_ids: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    finished: bool = False
    finish_reason: str | None = None
    past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    num_computed_tokens: int = 0

    @property
    def all_token_ids(self) -> torch.Tensor:
        """返回 prompt + generated 的完整序列"""
        if not self.generated_token_ids:
            return self.prompt_token_ids

        # 确保 generated tokens 在同一设备上
        generated = torch.tensor(
            self.generated_token_ids,
            dtype=torch.long,
            device=self.prompt_token_ids.device,
        )
        return torch.cat([self.prompt_token_ids, generated])

    @property
    def num_prompt_tokens(self) -> int:
        """Prompt token 数量"""
        return len(self.prompt_token_ids)

    @property
    def num_generated_tokens(self) -> int:
        """已生成的 token 数量"""
        return len(self.generated_token_ids)

    @property
    def num_total_tokens(self) -> int:
        """总 token 数（prompt + generated）"""
        return self.num_prompt_tokens + self.num_generated_tokens

    @property
    def is_prefill(self) -> bool:
        """是否处于 prefill 阶段"""
        return self.num_computed_tokens < self.num_prompt_tokens

    def add_token(self, token_id: int, logprob: float) -> None:
        """添加新生成的 token"""
        self.generated_token_ids.append(token_id)
        self.logprobs.append(logprob)

    def mark_finished(self, reason: str) -> None:
        """标记序列完成"""
        self.finished = True
        self.finish_reason = reason
