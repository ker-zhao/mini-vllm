"""第 6/8 步：Engine —— 唯一的生成原语 Engine.step()

前置阅读：scheduler.py、model_runner.py

整个系统的自回归循环只有这一处：

    schedule()  → 决定本步算哪些序列
    execute()   → 前向 + 采样
    update()    → 写回 token、判断停止、释放 block

`generate` / `generate_batch` 只是反复调用 `step()` 的收集器；AsyncEngine 在
后台线程里调的也是同一个 `step()`。两者都不另写循环。

不变量：
  1. `step()` 非线程安全，同一时刻只能有一个驱动者
  2. PagedAttention 的可用性在这里判定一次（配置 ∧ 模型能力），下游只看 block_manager 是否为 None
"""

import dataclasses
import logging
from dataclasses import dataclass, field

import torch

from minivllm.model_runner import ModelRunner, ModelRunnerOutput
from minivllm.models.base_model import BaseModel
from minivllm.scheduler import Scheduler, SchedulerConfig
from minivllm.sequence import GenerationRequest, Sequence

logger = logging.getLogger(__name__)

__all__ = ["Engine", "StepResult"]


@dataclass
class StepResult:
    """一步的产出。

    Attributes:
        tokens: {request_id: (token_id, logprob)}，本步每个活跃序列采出的 token
        finished: 本步完成的序列（已在 Scheduler 里释放 block）
    """

    tokens: dict[str, tuple[int, float]] = field(default_factory=dict)
    finished: list[Sequence] = field(default_factory=list)


class Engine:
    """推理引擎：一次 continuous batching 迭代的编排者。"""

    def __init__(
        self,
        model: BaseModel,
        scheduler_config: SchedulerConfig | None = None,
        device: str = "cuda",
        model_config=None,
    ):
        """
        Args:
            model: 语言模型
            scheduler_config: 调度配置（None 用默认值）
            device: 设备（cuda / cuda:N / cpu）
            model_config: 模型配置，初始化 PagedAttention 的物理 KV 池时用
        """
        self.model = model
        self.device = device

        config = scheduler_config or SchedulerConfig()

        # 模型声明不支持 PagedAttention 时自动降级（Qwen3.5 的 GDN 层持有
        # recurrent state，无法分页）。判断只在这里做一次。
        if config.enable_paged_attention and not model.supports_paged_attention:
            logger.warning(
                "%s 不支持 PagedAttention，已自动切换为传统 KV cache", type(model).__name__
            )
            config = dataclasses.replace(config, enable_paged_attention=False)

        # Paged 路径的 RoPE 不再逐层做 position 越界检查，这里一次性保证
        # 允许的最长上下文不会超出模型的 cos/sin 表。
        if config.enable_paged_attention:
            model_cfg = model_config if model_config is not None else getattr(model, "config", None)
            max_positions = getattr(model_cfg, "max_position_embeddings", None)
            if max_positions is not None and config.max_model_len > max_positions:
                raise ValueError(
                    f"max_model_len={config.max_model_len} 超过模型的 "
                    f"max_position_embeddings={max_positions}"
                )

        # KV cache 的 dtype 必须跟随模型实际 dtype（load_model 可能被显式指定）
        model_dtype = next(model.parameters(), torch.empty(0)).dtype
        self.scheduler = Scheduler(
            config, model_config=model_config, model_dtype=model_dtype, device=device
        )
        self.model_runner = ModelRunner(
            model, device=device, block_manager=self.scheduler.get_block_manager()
        )

    # ---- 请求入口 --------------------------------------------------------

    def add_request(self, request: GenerationRequest) -> None:
        """接收一个请求：在这里创建它的运行态 `Sequence` 并入队。"""
        self.scheduler.add(Sequence(request=request))

    def abort_request(self, request_id: str) -> Sequence | None:
        """中止请求，返回被中止的序列（找不到返回 None）。"""
        return self.scheduler.abort(request_id)

    @property
    def has_unfinished(self) -> bool:
        return self.scheduler.has_unfinished

    def get_sequence(self, request_id: str) -> Sequence | None:
        return self.scheduler.get_sequence(request_id)

    def get_stats(self) -> dict:
        return self.scheduler.stats()

    # ---- 唯一的生成原语 --------------------------------------------------

    def step(self) -> StepResult:
        """推进一步：调度一批 → 前向采样 → 更新状态。

        非线程安全：同一时刻只允许一个驱动者（同步 API 或 AsyncEngine 的
        worker 线程，不能两者并用）。
        """
        plan = self.scheduler.schedule()
        if plan.is_empty:
            return StepResult()

        output: ModelRunnerOutput = self.model_runner.execute(plan, self.scheduler.running)
        finished = self.scheduler.update_from_output(plan, output)

        tokens = {
            rid: (token_id, output.logprobs[rid])
            for rid, token_id in output.sampled_token_ids.items()
        }
        return StepResult(tokens=tokens, finished=finished)

    # ---- 同步便捷 API（建立在 step 之上）--------------------------------

    def generate(self, request: GenerationRequest) -> Sequence:
        """同步生成单个请求，返回完成的 Sequence。"""
        self.add_request(request)
        while self.has_unfinished:
            for sequence in self.step().finished:
                if sequence.request_id == request.request_id:
                    return sequence

        final = self.get_sequence(request.request_id)
        if final is None:
            raise RuntimeError(f"Request {request.request_id} 未找到")
        return final

    def generate_batch(self, requests: list[GenerationRequest]) -> list[Sequence]:
        """同步生成一批请求（共享同一个 continuous batching 批次）。"""
        for request in requests:
            self.add_request(request)

        finished: dict[str, Sequence] = {}
        while self.has_unfinished and len(finished) < len(requests):
            for sequence in self.step().finished:
                finished[sequence.request_id] = sequence

        # 按调用方给的顺序返回；被中止的请求从 scheduler 的 finished 里补
        results: list[Sequence] = []
        for request in requests:
            found = finished.get(request.request_id) or self.get_sequence(request.request_id)
            if found is None:
                raise RuntimeError(f"Request {request.request_id} 未找到")
            results.append(found)
        return results
