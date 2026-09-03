"""Scheduler for request scheduling and continuous batching."""

from collections import deque

from minillm.core.model_runner_output import ModelRunnerOutput
from minillm.generation.request import GenerationRequest, RequestStatus
from minillm.generation.sequence import Sequence
from minillm.scheduler.policy import SchedulingPolicy
from minillm.scheduler.scheduler_config import SchedulerConfig
from minillm.scheduler.scheduler_output import ScheduledRequest, SchedulerOutput


class Scheduler:
    """
    请求调度器

    负责管理请求队列、调度决策和 continuous batching

    设计考虑：
    - 支持 FCFS 和 Priority 调度策略
    - Continuous batching: 动态添加/移除序列
    - 为未来的 BlockManager 和 PagedAttention 预留接口
    """

    def __init__(self, config: SchedulerConfig):
        self.config = config

        # 请求队列：waiting -> running -> finished
        self.waiting: deque[GenerationRequest] = deque()
        self.running: dict[str, tuple[GenerationRequest, Sequence]] = {}
        self.finished: dict[str, Sequence] = {}

        # 调度策略
        self.policy = config.policy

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

        Returns:
            SchedulerOutput: 调度结果
        """
        scheduled_requests = []
        num_prefill_tokens = 0
        num_decode_tokens = 0
        ignored_requests = []

        # 1. 首先调度所有 running 请求（decode 阶段）
        for request_id, (_request, sequence) in self.running.items():
            if sequence.finished:
                continue

            # Decode 阶段每个请求处理 1 个 token
            scheduled_requests.append(ScheduledRequest(request_id=request_id, num_tokens=1))
            num_decode_tokens += 1

        # 2. 尝试从 waiting 队列调度新请求（prefill 阶段）
        current_num_seqs = len(self.running)
        current_num_tokens = num_decode_tokens

        while self.waiting:
            # 检查是否超过最大序列数
            if current_num_seqs >= self.config.max_num_seqs:
                # 记录被忽略的请求
                ignored_requests.extend([req.request_id for req in self.waiting])
                break

            request = self.waiting[0]

            # 检查是否超过最大 token 数
            num_prompt_tokens = request.num_prompt_tokens
            if current_num_tokens + num_prompt_tokens > self.config.max_num_batched_tokens:
                # 无法在本轮调度此请求
                ignored_requests.append(request.request_id)
                break

            # 调度此请求
            request = self.waiting.popleft()
            request.status = RequestStatus.RUNNING

            # 创建对应的 Sequence
            sequence = Sequence(
                request_id=request.request_id,
                prompt_token_ids=request.prompt_token_ids,
                num_computed_tokens=0,
            )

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

        return SchedulerOutput(
            scheduled_requests=scheduled_requests,
            num_prefill_tokens=num_prefill_tokens,
            num_decode_tokens=num_decode_tokens,
            ignored_requests=ignored_requests,
        )

    def update_from_output(
        self, scheduler_output: SchedulerOutput, model_runner_output: ModelRunnerOutput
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

                # 如果 prefill 完成，第一个生成的 token 就是采样的结果
                if not sequence.is_prefill:
                    sequence.add_token(token_id, logprob)
            else:
                # Decode 阶段：添加生成的 token
                sequence.add_token(token_id, logprob)
                sequence.num_computed_tokens += 1
                request.num_computed_tokens = sequence.num_computed_tokens

            # 更新 KV Cache
            if request_id in model_runner_output.kv_caches:
                sequence.past_key_values = model_runner_output.kv_caches[request_id]

            # 检查停止条件
            if self._check_finished(request, sequence, token_id):
                sequence.mark_finished(sequence.finish_reason)
                request.status = RequestStatus.FINISHED
                finished_sequences.append(sequence)

                # 从 running 移到 finished
                del self.running[request_id]
                self.finished[request_id] = sequence

        return finished_sequences

    def _check_finished(
        self, request: GenerationRequest, sequence: Sequence, token_id: int
    ) -> bool:
        """
        检查序列是否应该停止

        Args:
            request: 生成请求
            sequence: 序列状态
            token_id: 最新生成的 token

        Returns:
            是否应该停止
        """
        # 1. 检查是否遇到模型的 EOS token（最优先，这是模型自然结束的标志）
        if self.config.eos_token_id is not None and token_id == self.config.eos_token_id:
            sequence.finish_reason = "eos"
            return True

        # 2. 检查是否遇到用户自定义的停止 token
        if request.stop_tokens and token_id in request.stop_tokens:
            sequence.finish_reason = "stop_token"
            return True

        # 3. 检查是否达到最大生成长度
        if sequence.num_generated_tokens >= request.max_tokens:
            sequence.finish_reason = "max_tokens"
            return True

        # 4. 检查是否超过模型最大长度
        if sequence.num_total_tokens >= self.config.max_model_len:
            sequence.finish_reason = "length"
            return True

        return False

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
        """中止请求"""
        # 从 waiting 队列移除
        self.waiting = deque([req for req in self.waiting if req.request_id != request_id])

        # 从 running 队列移除
        if request_id in self.running:
            request, sequence = self.running[request_id]
            request.status = RequestStatus.ABORTED
            sequence.mark_finished("aborted")
            del self.running[request_id]
            self.finished[request_id] = sequence
