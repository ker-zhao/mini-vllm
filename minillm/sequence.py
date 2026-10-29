"""一个请求在系统里的两种形态：`GenerationRequest`（意图）与 `Sequence`（运行状态）。

- `GenerationRequest`：用户提交的**不可变**意图——prompt、采样参数、停止条件。
- `Sequence`：引擎内部的**可变**运行状态——已生成 token、KV cache、block 表。

这个二分是 vLLM 的核心模型：请求可以重放/重试，而序列只属于某一次调度。
"""

import time
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

import torch

from minillm.attention.block_table import BlockTable
from minillm.models.base_model import PastKeyValues

if TYPE_CHECKING:
    pass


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
        past_key_values: KV Cache，每层的 (key, value) tuple（传统方式）
        num_computed_tokens: 已计算的 token 数（包括 prompt）
        block_table: Paged Attention 的 block table（新方式）
        request: 原始请求对象（用于获取采样参数等）
    """

    request_id: str
    prompt_token_ids: torch.Tensor
    generated_token_ids: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    finished: bool = False
    finish_reason: str | None = None
    # 尾部 N 个 token 属于命中的停止序列：计入生成统计，但不进入文本输出
    stop_token_len: int = 0
    past_key_values: PastKeyValues | None = None
    num_computed_tokens: int = 0
    block_table: BlockTable | None = None
    request: "GenerationRequest | None" = None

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
        """已生成的 token 数量（含停止序列——它们确实被模型生成了）"""
        return len(self.generated_token_ids)

    @property
    def output_token_ids(self) -> list[int]:
        """进入文本输出的 token（不含尾部的停止序列）"""
        if self.stop_token_len:
            return self.generated_token_ids[: -self.stop_token_len]
        return self.generated_token_ids

    @property
    def num_output_tokens(self) -> int:
        """进入文本输出的 token 数量（不含停止序列）"""
        return len(self.output_token_ids)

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

    def mark_stop_sequence(self, n: int) -> None:
        """记录尾部 n 个 token 是命中的停止序列

        这些 token 是模型真实生成的，计入 num_generated_tokens（从而反映在
        completion_tokens / 吞吐统计里），但不出现在返回给客户端的文本中。

        Args:
            n: 停止序列的长度，<=0 时不做任何事
        """
        if n > 0:
            self.stop_token_len = n

    def get_len(self) -> int:
        """
        获取序列总长度（prompt + generated）

        这个方法用于 paged attention 计算需要的 block 数量。
        等价于 num_total_tokens，但更明确地表达用途。

        Returns:
            序列的总 token 数
        """
        return self.num_total_tokens

    def get_num_blocks(self, block_size: int) -> int:
        """
        计算序列需要的 block 数量

        Args:
            block_size: 每个 block 的 token 数

        Returns:
            需要的 block 数量（向上取整）

        Example:
            >>> seq.get_len() = 35, block_size = 16
            >>> seq.get_num_blocks(16) = 3  # 需要 3 个 blocks
        """
        total_len = self.get_len()
        return (total_len + block_size - 1) // block_size
