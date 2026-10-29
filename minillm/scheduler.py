"""Scheduler：请求排队、准入判断与 continuous batching。

一个请求在系统里依次经过 `waiting → running → finished` 三个容器：

- `waiting`：已到达、尚未分配 KV cache 的请求；
- `running`：本轮参与 forward 的序列（`{request_id: (request, sequence)}`）；
- `finished`：已完成/被中止的序列，供调用方取回结果。

`schedule()` 每步被调用一次，返回本轮要算的 `ScheduledRequest` 列表；
`update_from_output()` 把本步采样的 token 写回序列、判断停止条件并释放 block。
"""

from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

import torch

from minillm.attention.block_manager import BlockManager
from minillm.attention.block_table import BlockTable
from minillm.distributed.switch import tp_size
from minillm.sequence import GenerationRequest, RequestStatus, Sequence
from minillm.utils import resolve_dtype

if TYPE_CHECKING:
    from minillm.model_runner import ModelRunnerOutput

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
    """
    调度器配置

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
    enable_paged_attention: bool = True  # 启用以进行调试
    block_size: int = 16
    num_gpu_blocks: int = 1024

    def __post_init__(self):
        """验证配置参数"""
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
    ignored_requests: list[str] = field(default_factory=list)
    finished_request_ids: list[str] = field(default_factory=list)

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


def _local_kv_heads(num_kv_heads: int) -> int:
    """
    本 rank 实际持有的 KV head 数。

    K/V 的 head 与 Q 一样按 rank 连续同序划分，这样 PagedAttention 的 kernel
    能直接从张量形状推出 head 数，无需任何额外映射。
    """
    world = tp_size()
    if world > 1 and num_kv_heads % world != 0:
        raise ValueError(f"num_key_value_heads={num_kv_heads} 无法被 tp_size={world} 整除")
    return num_kv_heads // world


class Scheduler:
    """
    请求调度器

    负责管理请求队列、调度决策和 continuous batching

    设计考虑：
    - 支持 FCFS 和 Priority 调度策略
    - Continuous batching: 动态添加/移除序列
    - 支持 Paged Attention 的 BlockManager 集成
    """

    def __init__(
        self,
        config: SchedulerConfig,
        model_config=None,
        model_dtype=None,
        device: str | None = None,
    ):
        self.config = config

        # 请求队列：waiting -> running -> finished
        self.waiting: deque[GenerationRequest] = deque()
        self.running: dict[str, tuple[GenerationRequest, Sequence]] = {}
        self.finished: dict[str, Sequence] = {}

        # 调度策略
        self.policy = config.policy

        # BlockManager（用于 Paged Attention）
        self.block_manager: BlockManager | None = None
        if config.enable_paged_attention:
            if model_config is None:
                raise ValueError("model_config is required when enable_paged_attention=True")

            # head_dim 不切分（每个 head 的维度保持完整），切的是 head 的数量
            head_dim = model_config.hidden_size // model_config.num_attention_heads
            num_kv_heads = _local_kv_heads(model_config.num_key_value_heads)

            # KV cache 的 dtype 必须与模型权重一致，否则 PagedAttention 写入时
            # 会发生隐式降精度（或 dtype 不匹配报错）
            kv_dtype = resolve_dtype(model_dtype, fallback_from=model_config)

            self.block_manager = BlockManager(
                block_size=config.block_size,
                num_blocks=config.num_gpu_blocks,
                num_layers=model_config.num_hidden_layers,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                dtype=kv_dtype,
                device=device or ("cuda" if torch.cuda.is_available() else "cpu"),
                # 张量并行下固定打乱种子，让各 rank 的物理块顺序一致、便于复现；
                # 单卡时保持 None 以维持原有行为（零回归）
                shuffle_seed=0 if tp_size() > 1 else None,
            )

    def add_request(self, request: GenerationRequest) -> None:
        """
        添加新请求到等待队列

        Args:
            request: 生成请求
        """
        if request.status != RequestStatus.WAITING:
            request.status = RequestStatus.WAITING

        if self.policy == SchedulingPolicy.FCFS:
            self.waiting.append(request)
        elif self.policy == SchedulingPolicy.PRIORITY:
            # 优先队列：按优先级和到达时间排序
            # 简化实现：每次添加后重新排序
            self.waiting.append(request)
            self.waiting = deque(sorted(self.waiting))
        else:
            raise ValueError(f"Unknown scheduling policy: {self.policy}")

    def schedule(self) -> SchedulerOutput:
        """
        执行调度决策

        决定本轮调度哪些请求，考虑资源约束：
        - max_num_seqs: 最大并发序列数
        - max_num_batched_tokens: 单批次最大 token 数
        - block_manager: KV cache blocks 可用性（如果启用 Paged Attention）

        Returns:
            SchedulerOutput: 调度结果
        """
        import logging

        logger = logging.getLogger(__name__)

        scheduled_requests = []
        num_prefill_tokens = 0
        num_decode_tokens = 0
        ignored_requests = []

        # 诊断日志：调度开始
        logger.debug(
            f"[Scheduler.schedule] Start - waiting={len(self.waiting)}, "
            f"running={len(self.running)}, finished={len(self.finished)}"
        )

        # 1. 首先调度所有 running 请求（decode 阶段）
        for request_id, (_request, sequence) in list(self.running.items()):
            if sequence.finished:
                continue

            # 如果启用 Paged Attention，检查是否需要新的 block
            if (
                self.config.enable_paged_attention
                and self.block_manager is not None
                and sequence.block_table is not None
                and sequence.block_table.is_last_block_full()
            ):
                # 需要分配新 block
                if not self.block_manager.can_allocate(1):
                    # 内存不足，跳过此序列（等待下一轮）
                    ignored_requests.append(request_id)
                    continue

                # 分配新 block
                new_block_id = self.block_manager.allocate(1)[0]
                sequence.block_table.append_block(new_block_id)

            # Decode 阶段每个请求处理 1 个 token
            scheduled_requests.append(ScheduledRequest(request_id=request_id, num_tokens=1))
            num_decode_tokens += 1

        # 2. 尝试从 waiting 队列调度新请求（prefill 阶段）
        current_num_seqs = len(self.running)
        current_num_tokens = num_decode_tokens

        logger.debug(
            f"[Scheduler.schedule] Starting prefill scheduling - "
            f"current_seqs={current_num_seqs}, current_tokens={current_num_tokens}"
        )

        while self.waiting:
            # 检查是否超过最大序列数
            if current_num_seqs >= self.config.max_num_seqs:
                # 记录被忽略的请求
                logger.warning(
                    f"[Scheduler.schedule] Cannot schedule more requests: "
                    f"reached max_num_seqs={self.config.max_num_seqs}"
                )
                ignored_requests.extend([req.request_id for req in self.waiting])
                break

            request = self.waiting[0]

            # 检查是否超过最大 token 数
            num_prompt_tokens = request.num_prompt_tokens
            if current_num_tokens + num_prompt_tokens > self.config.max_num_batched_tokens:
                # 无法在本轮调度此请求
                logger.warning(
                    f"[Scheduler.schedule] Cannot schedule request {request.request_id}: "
                    f"would exceed max_num_batched_tokens "
                    f"(current={current_num_tokens}, need={num_prompt_tokens}, "
                    f"limit={self.config.max_num_batched_tokens})"
                )
                ignored_requests.append(request.request_id)
                break

            # 如果启用 Paged Attention，检查 block 可用性
            if self.config.enable_paged_attention and self.block_manager is not None:
                # 计算需要的 block 数量
                num_blocks_needed = (
                    num_prompt_tokens + self.config.block_size - 1
                ) // self.config.block_size

                if not self.block_manager.can_allocate(num_blocks_needed):
                    # 内存不足，停止调度
                    blocks_available = len(self.block_manager.free_blocks)
                    logger.warning(
                        f"[Scheduler.schedule] Cannot schedule request {request.request_id}: "
                        f"insufficient blocks (need={num_blocks_needed}, available={blocks_available})"
                    )
                    ignored_requests.append(request.request_id)
                    break

            # 调度此请求
            request = self.waiting.popleft()
            request.status = RequestStatus.RUNNING

            # 进入调度的请求必然已经过 tokenize（见 InferenceService 的参数校验）
            if request.prompt_token_ids is None:
                raise ValueError(f"Request {request.request_id} has no prompt_token_ids")

            logger.debug(
                f"[Scheduler.schedule] Scheduling request {request.request_id} "
                f"(prefill, {num_prompt_tokens} tokens)"
            )

            # 创建对应的 Sequence
            sequence = Sequence(
                request_id=request.request_id,
                prompt_token_ids=request.prompt_token_ids,
                num_computed_tokens=0,
                request=request,  # 保存对原始请求的引用
            )

            # 如果启用 Paged Attention，分配 blocks
            if self.config.enable_paged_attention and self.block_manager is not None:
                num_blocks_needed = (
                    num_prompt_tokens + self.config.block_size - 1
                ) // self.config.block_size
                block_ids = self.block_manager.allocate(num_blocks_needed)

                sequence.block_table = BlockTable(block_size=self.config.block_size)
                sequence.block_table.append_blocks(block_ids)

            # 加入 running 队列
            self.running[request.request_id] = (request, sequence)

            # 记录调度信息
            scheduled_requests.append(
                ScheduledRequest(
                    request_id=request.request_id,
                    num_tokens=num_prompt_tokens,
                )
            )
            num_prefill_tokens += num_prompt_tokens
            current_num_seqs += 1
            current_num_tokens += num_prompt_tokens

        # 诊断日志：调度结束
        logger.debug(
            f"[Scheduler.schedule] End - scheduled={len(scheduled_requests)}, "
            f"ignored={len(ignored_requests)}, still_waiting={len(self.waiting)}, "
            f"running={len(self.running)}"
        )

        return SchedulerOutput(
            scheduled_requests=scheduled_requests,
            num_prefill_tokens=num_prefill_tokens,
            num_decode_tokens=num_decode_tokens,
            ignored_requests=ignored_requests,
        )

    def update_from_output(
        self, scheduler_output: SchedulerOutput, model_runner_output: "ModelRunnerOutput"
    ) -> list[Sequence]:
        """
        根据模型输出更新调度器状态

        Args:
            scheduler_output: 本轮的调度输出
            model_runner_output: 模型运行器的输出

        Returns:
            本轮完成的序列列表
        """
        finished_sequences = []

        # 更新每个被调度的请求
        for scheduled_req in scheduler_output.scheduled_requests:
            request_id = scheduled_req.request_id

            if request_id not in self.running:
                # 请求可能已经完成
                continue

            request, sequence = self.running[request_id]

            # 获取采样的 token
            if request_id not in model_runner_output.sampled_token_ids:
                continue

            token_id = model_runner_output.sampled_token_ids[request_id]
            logprob = model_runner_output.logprobs[request_id]

            # 更新序列状态
            if sequence.is_prefill:
                # Prefill 阶段：更新已计算的 token 数
                sequence.num_computed_tokens += scheduled_req.num_tokens
                request.num_computed_tokens = sequence.num_computed_tokens

                # 如果启用 Paged Attention，更新 block table 的填充计数
                if self.config.enable_paged_attention and sequence.block_table is not None:
                    sequence.block_table.num_filled_tokens = sequence.num_computed_tokens

                # 如果 prefill 完成，第一个生成的 token 就是采样的结果
                if not sequence.is_prefill:
                    sequence.add_token(token_id, logprob)
                    # 更新 block table 填充计数（加上生成的 token）
                    if self.config.enable_paged_attention and sequence.block_table is not None:
                        sequence.block_table.num_filled_tokens += 1
            else:
                # Decode 阶段：添加生成的 token
                sequence.add_token(token_id, logprob)
                sequence.num_computed_tokens += 1
                request.num_computed_tokens = sequence.num_computed_tokens

                # 更新 block table 填充计数
                if self.config.enable_paged_attention and sequence.block_table is not None:
                    sequence.block_table.num_filled_tokens += 1

            # 更新 KV Cache（传统方式）
            if request_id in model_runner_output.kv_caches:
                sequence.past_key_values = model_runner_output.kv_caches[request_id]

            # 检查停止条件（命中 stop 序列时 stop_token_len 已在其中记录）
            finish_reason = self._get_finish_reason(request, sequence, token_id)
            if finish_reason is not None:
                sequence.mark_finished(finish_reason)
                request.status = RequestStatus.FINISHED
                finished_sequences.append(sequence)

                # 释放 blocks（如果启用 Paged Attention）
                if (
                    self.config.enable_paged_attention
                    and self.block_manager is not None
                    and sequence.block_table is not None
                ):
                    self.block_manager.free(sequence.block_table.block_ids)

                # 从 running 移到 finished
                del self.running[request_id]
                self.finished[request_id] = sequence

        return finished_sequences

    def _get_finish_reason(
        self, request: GenerationRequest, sequence: Sequence, token_id: int
    ) -> str | None:
        """
        判断序列是否应该停止，并返回停止原因

        Args:
            request: 生成请求
            sequence: 序列状态
            token_id: 最新生成的 token

        Returns:
            停止原因（eos/stop_token/max_tokens/length）；None 表示继续生成
        """
        # 1. 检查是否遇到模型的 EOS token（最优先，这是模型自然结束的标志）
        if self.config.eos_token_id is not None and token_id == self.config.eos_token_id:
            return "eos"

        # 2. 检查是否遇到用户自定义的停止序列（尾部 token 序列匹配）
        stop_len = request.matched_stop_length(sequence.generated_token_ids)
        if stop_len:
            sequence.mark_stop_sequence(stop_len)
            return "stop_token"

        # 3. 检查是否达到最大生成长度
        if sequence.num_generated_tokens >= request.max_tokens:
            return "max_tokens"

        # 4. 检查是否超过模型最大长度
        if sequence.num_total_tokens >= self.config.max_model_len:
            return "length"

        return None

    def get_sequence(self, request_id: str) -> Sequence | None:
        """获取序列（从 running 或 finished）"""
        if request_id in self.running:
            return self.running[request_id][1]
        return self.finished.get(request_id)

    def has_unfinished_requests(self) -> bool:
        """是否还有未完成的请求"""
        return len(self.waiting) > 0 or len(self.running) > 0

    def num_waiting_requests(self) -> int:
        """等待中的请求数"""
        return len(self.waiting)

    def num_running_requests(self) -> int:
        """运行中的请求数"""
        return len(self.running)

    def num_finished_requests(self) -> int:
        """已完成的请求数"""
        return len(self.finished)

    def abort_request(self, request_id: str) -> None:
        """中止请求

        无论请求处于 waiting 还是 running，都要在 ``finished`` 里留下一个已完成的
        Sequence：调用方（AsyncEngine）是靠 ``finished`` 里的序列来唤醒 Future /
        流式生成器的，若只是把请求从 waiting 队列里移除，调用方将永远阻塞。
        """
        # waiting：尚未建立 Sequence，这里补一个已中止的
        for request in list(self.waiting):
            if request.request_id != request_id:
                continue

            self.waiting.remove(request)
            request.status = RequestStatus.ABORTED

            prompt_ids = request.prompt_token_ids
            if prompt_ids is None:
                prompt_ids = torch.empty(0, dtype=torch.long)

            sequence = Sequence(
                request_id=request.request_id,
                prompt_token_ids=prompt_ids,
                request=request,
            )
            sequence.mark_finished("aborted")
            self.finished[request_id] = sequence
            return

        # running：正常释放资源并记录
        if request_id in self.running:
            request, sequence = self.running[request_id]
            request.status = RequestStatus.ABORTED
            sequence.mark_finished("aborted")

            # 释放 blocks（如果启用 Paged Attention）
            if (
                self.config.enable_paged_attention
                and self.block_manager is not None
                and sequence.block_table is not None
            ):
                self.block_manager.free(sequence.block_table.block_ids)

            del self.running[request_id]
            self.finished[request_id] = sequence

    def get_block_manager(self) -> BlockManager | None:
        """获取 BlockManager 实例"""
        return self.block_manager

    def get_num_free_blocks(self) -> int:
        """获取空闲 block 数量"""
        if self.block_manager is None:
            return 0
        return len(self.block_manager.free_blocks)
