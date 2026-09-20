"""Inference engine that integrates Scheduler and ModelRunner."""

import dataclasses
import logging
from collections.abc import Iterator

import torch

from minillm.core import ModelRunner
from minillm.generation.request import GenerationRequest
from minillm.generation.sequence import Sequence
from minillm.models.base_model import BaseModel
from minillm.scheduler import Scheduler, SchedulerConfig

logger = logging.getLogger(__name__)


class Engine:
    """
    推理引擎

    集成 Scheduler 和 ModelRunner，提供高级 API

    使用示例:
        engine = Engine(model, config)
        request = GenerationRequest(prompt="Hello", prompt_token_ids=...)
        sequence = engine.generate(request)
    """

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
            scheduler_config: 调度器配置（None 使用默认配置）
            device: 设备（cuda/cpu）
            model_config: 模型配置（用于 PagedAttention 的 BlockManager 初始化）
        """
        self.model = model
        self.device = device

        # 初始化组件
        if scheduler_config is None:
            scheduler_config = SchedulerConfig()

        # 模型声明不支持 PagedAttention 时自动降级为传统 KV cache
        # （如 Qwen3.5：GDN 线性注意力层持有 recurrent state，无法分页）
        if scheduler_config.enable_paged_attention and not getattr(
            model, "supports_paged_attention", True
        ):
            logger.warning(
                "%s 不支持 PagedAttention，已自动切换为传统 KV cache",
                type(model).__name__,
            )
            scheduler_config = dataclasses.replace(scheduler_config, enable_paged_attention=False)

        # KV cache 的 dtype 必须跟随模型实际 dtype（而非 config 中的声明值，
        # 因为 load_model 可能被显式指定为其他 dtype）
        model_dtype = next(model.parameters(), torch.empty(0)).dtype
        self.scheduler = Scheduler(
            scheduler_config,
            model_config=model_config,
            model_dtype=model_dtype,
            # 张量并行下必须是具体设备（cuda:N），否则 KV cache 会落到 device 0
            device=device,
        )
        self.model_runner = ModelRunner(
            model, device=device, block_manager=self.scheduler.get_block_manager()
        )

    def generate(self, request: GenerationRequest) -> Sequence:
        """
        同步生成单个请求

        Args:
            request: 生成请求

        Returns:
            完成的 Sequence
        """
        # 添加请求
        self.scheduler.add_request(request)

        # 生成循环
        while self.scheduler.has_unfinished_requests():
            # 调度
            sched_output = self.scheduler.schedule()

            if sched_output.is_empty:
                break

            # 准备运行中的序列
            running_sequences = {
                req_id: seq for req_id, (req, seq) in self.scheduler.running.items()
            }

            # 执行模型
            model_output = self.model_runner.execute_model(sched_output, running_sequences)

            # 更新状态
            finished = self.scheduler.update_from_output(sched_output, model_output)

            # 如果请求完成，返回结果
            for seq in finished:
                if seq.request_id == request.request_id:
                    return seq

        # 如果循环结束还未完成，获取最终状态
        sequence = self.scheduler.get_sequence(request.request_id)
        if sequence is None:
            raise RuntimeError(f"Request {request.request_id} not found")

        return sequence

    def generate_stream(self, request: GenerationRequest) -> Iterator[tuple[int, float]]:
        """
        流式生成单个请求

        Args:
            request: 生成请求

        Yields:
            (token_id, logprob) 元组
        """
        # 添加请求
        self.scheduler.add_request(request)

        # 生成循环
        while self.scheduler.has_unfinished_requests():
            # 调度
            sched_output = self.scheduler.schedule()

            if sched_output.is_empty:
                break

            # 准备运行中的序列
            running_sequences = {
                req_id: seq for req_id, (req, seq) in self.scheduler.running.items()
            }

            # 执行模型
            model_output = self.model_runner.execute_model(sched_output, running_sequences)

            # 更新状态
            finished = self.scheduler.update_from_output(sched_output, model_output)

            # 如果本请求有输出，yield
            if request.request_id in model_output.sampled_token_ids:
                token_id = model_output.sampled_token_ids[request.request_id]
                logprob = model_output.logprobs[request.request_id]
                yield (token_id, logprob)

            # 检查是否完成
            for seq in finished:
                if seq.request_id == request.request_id:
                    return

    def generate_batch(self, requests: list[GenerationRequest]) -> list[Sequence]:
        """
        批量生成多个请求

        利用 continuous batching 并发处理

        Args:
            requests: 请求列表

        Returns:
            完成的序列列表
        """
        # 添加所有请求
        for request in requests:
            self.scheduler.add_request(request)

        # 记录请求 ID
        request_ids = {req.request_id for req in requests}
        completed_sequences = {}

        # 生成循环
        while self.scheduler.has_unfinished_requests():
            # 调度
            sched_output = self.scheduler.schedule()

            if sched_output.is_empty:
                break

            # 准备运行中的序列
            running_sequences = {
                req_id: seq for req_id, (req, seq) in self.scheduler.running.items()
            }

            # 执行模型
            model_output = self.model_runner.execute_model(sched_output, running_sequences)

            # 更新状态
            finished = self.scheduler.update_from_output(sched_output, model_output)

            # 收集完成的序列
            for seq in finished:
                if seq.request_id in request_ids:
                    completed_sequences[seq.request_id] = seq

            # 如果所有请求都完成，退出
            if len(completed_sequences) == len(requests):
                break

        # 按原始顺序返回
        return [completed_sequences[req.request_id] for req in requests]

    def abort_request(self, request_id: str) -> None:
        """中止请求"""
        self.scheduler.abort_request(request_id)

    def get_stats(self) -> dict:
        """获取引擎统计信息"""
        return {
            "num_waiting": self.scheduler.num_waiting_requests(),
            "num_running": self.scheduler.num_running_requests(),
            "num_finished": self.scheduler.num_finished_requests(),
        }
