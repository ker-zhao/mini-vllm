"""第 4/8 步：Scheduler —— 连续批处理

前置阅读：sequence.py、attention/block_manager.py

一个序列依次经过三个容器：waiting（已到达、还没算过）→ running（本轮参与
forward）→ finished（已完成或中止，等调用方取走）。`schedule()` 每步决定
"这一轮算谁、各算多少 token"，`update_from_output()` 把结果写回并释放块。

不变量：
  1. running 里的序列每步恰好推进 1 个 token（prefill 那一步除外）
  2. 序列完成的**当步**就释放 block，同一轮 waiting 里的请求可以立刻用上
  3. Scheduler 不创建 Sequence、不决定 finish_reason（那是 Sequence 的事）
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

import torch

from minivllm.attention.block_manager import BlockManager
from minivllm.attention.block_table import BlockTable
from minivllm.distributed.switch import tp_size
from minivllm.sequence import FINISH_ABORTED, Sequence
from minivllm.utils import resolve_dtype

if TYPE_CHECKING:
    from minivllm.model_runner import ModelRunnerOutput

logger = logging.getLogger(__name__)

__all__ = [
    "ScheduledRequest",
    "Scheduler",
    "SchedulerConfig",
    "SchedulerOutput",
    "SchedulingPolicy",
]


class SchedulingPolicy(StrEnum):
    """调度策略枚举"""

    FCFS = "fcfs"  # First-Come-First-Served
    PRIORITY = "priority"  # Priority-based scheduling


@dataclass
class SchedulerConfig:
    """调度器配置

    Attributes:
        max_num_seqs: 最大并发序列数
        max_num_batched_tokens: 单批次最大 token 数（prefill + decode）
        max_model_len: 模型支持的最大序列长度
        policy: 调度策略（fcfs 或 priority）
        eos_token_id: 模型的 EOS token ID（用于判断生成结束）
        enable_paged_attention: 是否启用 Paged Attention
        block_size: 每个 block 的 token 数（用于 Paged Attention）
        num_gpu_blocks: GPU 上的 block 总数（用于 Paged Attention）
    """

    max_num_seqs: int = 256
    max_num_batched_tokens: int = 2048
    max_model_len: int = 2048
    policy: SchedulingPolicy = SchedulingPolicy.FCFS
    eos_token_id: int | None = None
    enable_paged_attention: bool = True
    block_size: int = 16
    num_gpu_blocks: int = 1024

    def __post_init__(self):
        if self.max_num_seqs <= 0:
            raise ValueError(f"max_num_seqs must be positive, got {self.max_num_seqs}")
        if self.max_num_batched_tokens <= 0:
            raise ValueError(
                f"max_num_batched_tokens must be positive, got {self.max_num_batched_tokens}"
            )
        if self.max_model_len <= 0:
            raise ValueError(f"max_model_len must be positive, got {self.max_model_len}")
        if isinstance(self.policy, str):
            self.policy = SchedulingPolicy(self.policy)


@dataclass
class ScheduledRequest:
    """本轮要算的一个序列。

    Attributes:
        request_id: 请求 ID
        num_new_tokens: 本步要算多少 token——prefill 是 prompt 长度，decode 是 1
    """

    request_id: str
    num_new_tokens: int


@dataclass
class SchedulerOutput:
    """本轮调度结果。

    Attributes:
        scheduled_requests: 参与本轮 forward 的序列
        num_prefill_tokens: prefill 阶段的总 token 数
        num_decode_tokens: decode 阶段的总 token 数
        ignored_requests: 因资源限制本轮没能调度的 waiting 请求
    """

    scheduled_requests: list[ScheduledRequest]
    num_prefill_tokens: int = 0
    num_decode_tokens: int = 0
    ignored_requests: list[str] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return len(self.scheduled_requests) == 0


def _local_kv_heads(num_kv_heads: int) -> int:
    """本 rank 实际持有的 KV head 数。

    K/V 的 head 与 Q 一样按 rank 连续同序划分，这样 PagedAttention 的 kernel
    能直接从张量形状推出 head 数，无需任何额外映射。
    """
    world = tp_size()
    if world > 1 and num_kv_heads % world != 0:
        raise ValueError(f"num_key_value_heads={num_kv_heads} 无法被 tp_size={world} 整除")
    return num_kv_heads // world


class Scheduler:
    """请求调度器：管理三个队列、做准入判断、维护 block 生命周期。"""

    def __init__(
        self,
        config: SchedulerConfig,
        model_config=None,
        model_dtype=None,
        device: str | None = None,
    ):
        self.config = config

        self.waiting: deque[Sequence] = deque()
        self.running: dict[str, Sequence] = {}
        self.finished: dict[str, Sequence] = {}

        # PagedAttention 的物理 KV 池；关闭时为 None，其余代码只判断 is None
        self.block_manager: BlockManager | None = None
        if config.enable_paged_attention:
            if model_config is None:
                raise ValueError("model_config is required when enable_paged_attention=True")

            head_dim = model_config.hidden_size // model_config.num_attention_heads
            num_kv_heads = _local_kv_heads(model_config.num_key_value_heads)

            # KV cache 的 dtype 必须与模型权重一致，否则写入时会隐式降精度
            kv_dtype = resolve_dtype(model_dtype, fallback_from=model_config)

            self.block_manager = BlockManager(
                block_size=config.block_size,
                num_blocks=config.num_gpu_blocks,
                num_layers=model_config.num_hidden_layers,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                dtype=kv_dtype,
                device=device or ("cuda" if torch.cuda.is_available() else "cpu"),
                # 张量并行下固定打乱种子，让各 rank 的物理块顺序一致
                shuffle_seed=0 if tp_size() > 1 else None,
            )

    # ---- 队列管理 --------------------------------------------------------

    def add(self, sequence: Sequence) -> None:
        """把新序列放进等待队列。Priority 策略下按 (priority, arrival_time) 排序。"""
        if self.config.policy == SchedulingPolicy.PRIORITY:
            self.waiting.append(sequence)
            self.waiting = deque(sorted(self.waiting, key=_priority_key))
        else:
            self.waiting.append(sequence)

    def abort(self, request_id: str) -> Sequence | None:
        """中止一个序列并返回它（供调用方唤醒等待者）。

        被中止的序列会进入 `finished` 且 `finish_reason == "aborted"`。
        找不到时返回 None。
        """
        sequence = self.running.pop(request_id, None)
        if sequence is None:
            for candidate in list(self.waiting):
                if candidate.request_id == request_id:
                    self.waiting.remove(candidate)
                    sequence = candidate
                    break
        if sequence is None:
            return None

        sequence.mark_finished(FINISH_ABORTED)
        self._release_blocks(sequence)
        self.finished[request_id] = sequence
        return sequence

    @property
    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    # ---- 调度 ------------------------------------------------------------

    def schedule(self) -> SchedulerOutput:
        """决定本轮算哪些序列。

        规则：running 里的序列每步各推进 1 个 token（decode）；waiting 里的序列
        按到达顺序整段 prefill，受 `max_num_seqs`、`max_num_batched_tokens` 与
        空闲 block 三者约束。排不下的序列留在 waiting 里，下一轮再试。
        """
        scheduled: list[ScheduledRequest] = []
        num_prefill_tokens = 0
        num_decode_tokens = 0
        ignored: list[str] = []

        # 1. running：decode，每个序列 1 个 token
        for request_id, sequence in list(self.running.items()):
            if not self._reserve_decode_slot(sequence):
                logger.debug("序列 %s 拿不到新 block，本轮跳过", request_id)
                ignored.append(request_id)
                continue
            scheduled.append(ScheduledRequest(request_id, num_new_tokens=1))
            num_decode_tokens += 1

        # 2. waiting：prefill，整段 prompt 一次算完
        num_seqs = len(self.running)
        num_tokens = num_decode_tokens
        while self.waiting:
            sequence = self.waiting[0]
            num_prompt_tokens = sequence.num_prompt_tokens

            if num_seqs >= self.config.max_num_seqs:
                ignored.extend(seq.request_id for seq in self.waiting)
                break

            if num_tokens + num_prompt_tokens > self.config.max_num_batched_tokens:
                logger.warning(
                    "跳过 %s：本轮 token 预算不足（已用 %d，需要 %d，上限 %d）",
                    sequence.request_id,
                    num_tokens,
                    num_prompt_tokens,
                    self.config.max_num_batched_tokens,
                )
                ignored.append(sequence.request_id)
                break

            if not self._reserve_prefill_blocks(sequence):
                ignored.append(sequence.request_id)
                break

            self.waiting.popleft()
            self.running[sequence.request_id] = sequence
            scheduled.append(
                ScheduledRequest(sequence.request_id, num_new_tokens=num_prompt_tokens)
            )
            num_prefill_tokens += num_prompt_tokens
            num_seqs += 1
            num_tokens += num_prompt_tokens

        return SchedulerOutput(
            scheduled_requests=scheduled,
            num_prefill_tokens=num_prefill_tokens,
            num_decode_tokens=num_decode_tokens,
            ignored_requests=ignored,
        )

    def _reserve_prefill_blocks(self, sequence: Sequence) -> bool:
        """为 waiting 序列分配装下整个 prompt 的 block；内存不足返回 False。"""
        if self.block_manager is None:
            return True

        num_blocks = _blocks_for(sequence.num_prompt_tokens, self.config.block_size)
        if not self.block_manager.can_allocate(num_blocks):
            logger.warning(
                "跳过 %s：需要 %d 个 block，只剩 %d",
                sequence.request_id,
                num_blocks,
                self.block_manager.get_num_free_blocks(),
            )
            return False

        sequence.block_table = BlockTable(block_size=self.config.block_size)
        sequence.block_table.append_blocks(self.block_manager.allocate(num_blocks))
        return True

    def _reserve_decode_slot(self, sequence: Sequence) -> bool:
        """确保序列能再写 1 个 token 的 KV；必要时扩一个 block。"""
        if self.block_manager is None or sequence.block_table is None:
            return True

        needed = _blocks_for(sequence.num_computed_tokens + 1, self.config.block_size)
        extra = needed - len(sequence.block_table.block_ids)
        if extra <= 0:
            return True

        if not self.block_manager.can_allocate(extra):
            return False

        sequence.block_table.append_blocks(self.block_manager.allocate(extra))
        return True

    # ---- 状态更新 --------------------------------------------------------

    def update_from_output(
        self, plan: SchedulerOutput, output: ModelRunnerOutput
    ) -> list[Sequence]:
        """把模型输出写回序列，返回本轮完成的序列（已释放 block）。"""
        finished: list[Sequence] = []

        for scheduled in plan.scheduled_requests:
            request_id = scheduled.request_id
            sequence = self.running.get(request_id)
            token_id = output.sampled_token_ids.get(request_id)
            if sequence is None or token_id is None:
                continue

            sequence.add_token(token_id, output.logprobs[request_id])
            # 本步算过的 token 都已写进 KV cache（decode 时是上一步生成的那个）
            sequence.num_computed_tokens += scheduled.num_new_tokens

            if kvs := output.new_past_key_values.get(request_id):
                sequence.past_key_values = kvs

            finish_reason = sequence.should_stop(
                token_id,
                eos_token_id=self.config.eos_token_id,
                max_model_len=self.config.max_model_len,
            )
            if finish_reason is None:
                continue

            sequence.mark_finished(finish_reason)
            self._release_blocks(sequence)
            del self.running[request_id]
            self.finished[request_id] = sequence
            finished.append(sequence)

        return finished

    def _release_blocks(self, sequence: Sequence) -> None:
        if self.block_manager is not None and sequence.block_table is not None:
            self.block_manager.free(sequence.block_table.block_ids)
            sequence.block_table = None

    # ---- 查询 ------------------------------------------------------------

    def get_sequence(self, request_id: str) -> Sequence | None:
        if request_id in self.running:
            return self.running[request_id]
        return self.finished.get(request_id)

    def get_block_manager(self) -> BlockManager | None:
        return self.block_manager

    def stats(self) -> dict:
        return {
            "num_waiting": len(self.waiting),
            "num_running": len(self.running),
            "num_finished": len(self.finished),
        }


def _blocks_for(num_tokens: int, block_size: int) -> int:
    """装下 num_tokens 需要多少个 block（向上取整）。"""
    return (num_tokens + block_size - 1) // block_size


def _priority_key(sequence: Sequence) -> tuple[int, float]:
    return sequence.request.priority, sequence.request.arrival_time
