"""第 1/8 步：Sequence —— 一个请求在系统里的两种形态

前置阅读：无（这是阅读路线的起点）

- `GenerationRequest`：用户提交的**不可变**意图——prompt、采样参数、停止条件。
- `Sequence`：引擎内部的**可变**运行状态——已生成 token、KV cache、block 表。

这个二分是 vLLM 的核心模型：请求可以重放/重试，而序列只属于某一次调度。
序列的一切（request_id、prompt、采样参数）都从 `request` 取，不再复制一份。

不变量：
  1. `Sequence.num_computed_tokens` 是"已写进 KV cache 的 token 数"的**唯一真相**，
     其它地方（block 表、cache 长度）都从它推导，不另存一份
  2. `finish_reason is not None` 等价于"这个序列已完成"，没有单独的状态枚举
  3. 停止判定 `should_stop()` 是纯函数：只看请求参数与已生成 token
"""

import time
import uuid
from dataclasses import dataclass, field

import torch

from minivllm.attention.block_table import BlockTable
from minivllm.models.base_model import PastKeyValues

# finish_reason 的取值。内部用这一组，HTTP 层再映射成 OpenAI 的 stop / length。
FINISH_EOS = "eos"  # 生成到模型的 EOS token
FINISH_STOP = "stop_token"  # 命中用户给的 stop 序列
FINISH_MAX_TOKENS = "max_tokens"  # 达到请求的 max_tokens
FINISH_LENGTH = "length"  # 达到模型的 max_model_len
FINISH_ABORTED = "aborted"  # 调用方主动中止


@dataclass
class GenerationRequest:
    """用户提交的生成请求（不可变意图）。"""

    prompt: str
    prompt_token_ids: torch.Tensor | None = None
    max_tokens: int = 100
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    stop_sequences: list[list[int]] | None = None
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    arrival_time: float = field(default_factory=time.time)
    priority: int = 0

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
    """一次调度里的可变状态。所有"这个请求是谁"的信息都来自 `request`。

    Attributes:
        request: 原始请求，提供 prompt / 采样参数 / 停止条件
        generated_token_ids: 已生成的 tokens（含命中的停止序列）
        logprobs: 每个生成 token 的 log 概率
        num_computed_tokens: 已写入 KV cache 的 token 数——**唯一真相**
            prefill 阶段它小于 num_prompt_tokens，之后随 decoding 逐步增长
        block_table: PagedAttention 的逻辑块 → 物理块映射
        past_key_values: 传统 KV cache（每层一对 tensor），paged 模式下为 None
        finish_reason: 非 None 即表示已完成
        stop_token_len: 尾部多少个 token 属于命中的停止序列（不进入文本输出）
    """

    request: GenerationRequest
    generated_token_ids: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    num_computed_tokens: int = 0
    block_table: BlockTable | None = None
    past_key_values: PastKeyValues | None = None
    finish_reason: str | None = None
    stop_token_len: int = 0

    # ---- 从 request 转发的只读属性：不另存副本 ----------------------------

    @property
    def request_id(self) -> str:
        return self.request.request_id

    @property
    def prompt_token_ids(self) -> torch.Tensor:
        ids = self.request.prompt_token_ids
        if ids is None:
            raise ValueError(f"Request {self.request_id} has no prompt_token_ids")
        return ids

    @property
    def num_prompt_tokens(self) -> int:
        return self.request.num_prompt_tokens

    # ---- 状态查询 --------------------------------------------------------

    @property
    def finished(self) -> bool:
        return self.finish_reason is not None

    @property
    def is_prefill(self) -> bool:
        """是否还没算完 prompt"""
        return self.num_computed_tokens < self.num_prompt_tokens

    @property
    def all_token_ids(self) -> torch.Tensor:
        """prompt + generated 的完整序列"""
        if not self.generated_token_ids:
            return self.prompt_token_ids

        generated = torch.tensor(
            self.generated_token_ids,
            dtype=torch.long,
            device=self.prompt_token_ids.device,
        )
        return torch.cat([self.prompt_token_ids, generated])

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

    # ---- 状态变更 --------------------------------------------------------

    def add_token(self, token_id: int, logprob: float) -> None:
        """添加新生成的 token"""
        self.generated_token_ids.append(token_id)
        self.logprobs.append(logprob)

    def should_stop(
        self, token_id: int, *, eos_token_id: int | None, max_model_len: int
    ) -> str | None:
        """判断是否该停止；返回 finish_reason 或 None。

        顺序有讲究：EOS 最优先（模型自然结束），其次是用户给的 stop 序列，
        最后才是长度限制。
        """
        if eos_token_id is not None and token_id == eos_token_id:
            return FINISH_EOS

        stop_len = self.request.matched_stop_length(self.generated_token_ids)
        if stop_len:
            self.stop_token_len = stop_len
            return FINISH_STOP

        if self.num_generated_tokens >= self.request.max_tokens:
            return FINISH_MAX_TOKENS

        if self.num_total_tokens >= max_model_len:
            return FINISH_LENGTH

        return None

    def mark_finished(self, reason: str) -> None:
        """标记序列完成"""
        self.finish_reason = reason
