"""Model runner for batch execution."""

import torch

from minillm.core.model_runner_output import ModelRunnerOutput
from minillm.generation.sampler import Sampler
from minillm.generation.sequence import Sequence
from minillm.models.base_model import BaseModel
from minillm.scheduler.scheduler_output import SchedulerOutput


class ModelRunner:
    """
    模型批量执行器

    职责：
    - 从 SchedulerOutput 准备批量输入
    - 调用模型进行批量前向传播
    - 对所有序列进行批量采样
    - 返回 ModelRunnerOutput

    设计考虑：
    - 支持 Prefill + Decode 混合批次
    - 为未来的 PagedAttention 和 BlockManager 预留接口
    """

    def __init__(self, model: BaseModel, device: str = "cuda"):
        """
        Args:
            model: 语言模型
            device: 设备（cuda/cpu）
        """
        self.model = model
        self.device = device
        self.sampler = Sampler()

        # 缓存运行中的序列信息
        # 格式: {request_id: Sequence}
        self.running_sequences: dict[str, Sequence] = {}

    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        running_sequences: dict[str, Sequence],
    ) -> ModelRunnerOutput:
        """
        执行模型批量推理

        Args:
            scheduler_output: 调度器输出
            running_sequences: 当前运行中的序列（来自 Scheduler）

        Returns:
            ModelRunnerOutput: 模型输出结果
        """
        if scheduler_output.is_empty:
            return ModelRunnerOutput(
                sampled_token_ids={},
                logprobs={},
                kv_caches={},
            )

        # 更新缓存的序列信息
        self.running_sequences = running_sequences

        # 1. 准备批量输入
        batch_input_ids, batch_past_key_values, request_ids = self._prepare_batch_inputs(
            scheduler_output
        )

        # 2. 模型前向传播
        with torch.no_grad():
            logits, new_past_key_values = self._forward_batch(
                batch_input_ids, batch_past_key_values
            )

        # 3. 批量采样
        sampled_token_ids, logprobs = self._sample_batch(logits, request_ids)

        # 4. 整理 KV Cache
        kv_caches = self._organize_kv_caches(new_past_key_values, request_ids)

        return ModelRunnerOutput(
            sampled_token_ids=sampled_token_ids,
            logprobs=logprobs,
            kv_caches=kv_caches,
        )

    def _prepare_batch_inputs(
        self, scheduler_output: SchedulerOutput
    ) -> tuple[
        torch.Tensor | list[torch.Tensor],
        list[list[tuple[torch.Tensor, torch.Tensor]]] | None,
        list[str],
    ]:
        """
        准备批量输入

        处理 Prefill 和 Decode 混合批次

        Returns:
            (batch_input_ids, batch_past_key_values, request_ids)
        """
        batch_input_ids_list = []
        batch_past_key_values = []
        request_ids = []
        use_cache = True

        for scheduled_req in scheduler_output.scheduled_requests:
            request_id = scheduled_req.request_id
            sequence = self.running_sequences[request_id]

            if sequence.is_prefill:
                # Prefill 阶段：使用完整 prompt
                # 简化版：一次性处理整个 prompt（未来可支持 chunked prefill）
                input_ids = sequence.prompt_token_ids.unsqueeze(0)  # [1, prompt_len]
                past_kv = None
            else:
                # Decode 阶段：只使用最后生成的 token
                last_token_id = sequence.generated_token_ids[-1]
                input_ids = torch.tensor([[last_token_id]], dtype=torch.long, device=self.device)
                past_kv = sequence.past_key_values

            batch_input_ids_list.append(input_ids)
            batch_past_key_values.append(past_kv)
            request_ids.append(request_id)

        # 检查是否所有序列都在 decode 阶段且长度相同
        all_decode = all(not self.running_sequences[req_id].is_prefill for req_id in request_ids)

        if all_decode and len(batch_input_ids_list) > 1:
            # 所有都是 decode：可以合并成一个批次
            batch_input_ids: torch.Tensor | list[torch.Tensor] = torch.cat(
                batch_input_ids_list, dim=0
            )  # [batch_size, 1]
        else:
            # 有 prefill 或长度不同：逐个处理（简化实现）
            # 未来优化：支持 variable-length batching
            batch_input_ids = batch_input_ids_list
            use_cache = False  # 简化：单独处理时不使用 cache batching

        return batch_input_ids, batch_past_key_values if use_cache else None, request_ids

    def _forward_batch(
        self,
        batch_input_ids: torch.Tensor | list[torch.Tensor],
        batch_past_key_values: list[list[tuple[torch.Tensor, torch.Tensor]]] | None,
    ) -> tuple[list[torch.Tensor], list[list[tuple[torch.Tensor, torch.Tensor]]] | None]:
        """
        批量前向传播

        Returns:
            (logits_list, new_past_key_values_list)
        """
        if isinstance(batch_input_ids, list):
            # 逐个处理（简化版）
            logits_list = []
            new_past_kv_list = []

            for i, input_ids in enumerate(batch_input_ids):
                input_ids = input_ids.to(self.device)
                past_kv = batch_past_key_values[i] if batch_past_key_values else None

                logits, new_past_kv = self.model(
                    input_ids,
                    past_key_values=past_kv,
                    use_cache=True,
                )

                logits_list.append(logits)
                new_past_kv_list.append(new_past_kv)

            return logits_list, new_past_kv_list
        # 真正的批量处理（所有 decode）
        batch_input_ids = batch_input_ids.to(self.device)

        # 简化：当前不支持 batched KV cache
        # 未来需要支持 PagedAttention 来高效处理
        if batch_past_key_values and batch_past_key_values[0] is not None:
            # 有 KV cache：逐个处理
            logits_list = []
            new_past_kv_list = []

            for i in range(batch_input_ids.size(0)):
                input_ids = batch_input_ids[i : i + 1]
                past_kv = batch_past_key_values[i]

                logits, new_past_kv = self.model(
                    input_ids,
                    past_key_values=past_kv,
                    use_cache=True,
                )

                logits_list.append(logits)
                new_past_kv_list.append(new_past_kv)

            return logits_list, new_past_kv_list
        # 无 KV cache：可以真正批量处理
        logits, new_past_kv = self.model(
            batch_input_ids,
            past_key_values=None,
            use_cache=True,
        )

        # 拆分成列表
        logits_list = [logits[i : i + 1] for i in range(logits.size(0))]
        # 简化：返回 None（实际应该拆分 KV cache）
        new_past_kv_list = [None] * len(logits_list)

        return logits_list, new_past_kv_list

    def _sample_batch(
        self, logits_list: list[torch.Tensor], request_ids: list[str]
    ) -> tuple[dict[str, int], dict[str, float]]:
        """
        批量采样

        Args:
            logits_list: 每个请求的 logits [1, seq_len, vocab_size]
            request_ids: 请求 ID 列表

        Returns:
            (sampled_token_ids, logprobs)
        """
        sampled_token_ids = {}
        logprobs = {}

        for logits, request_id in zip(logits_list, request_ids, strict=False):
            # 获取最后一个 token 的 logits
            next_token_logits = logits[0, -1, :]  # [vocab_size]

            # 采样
            # 从 scheduler.running 获取原始请求的采样参数
            # 简化：这里直接使用默认参数，实际应该传递请求的采样参数
            token_id = self.sampler.sample(
                next_token_logits,
                temperature=1.0,  # 将在后续版本中从 request 获取
                top_k=-1,
                top_p=1.0,
            )

            # 计算 logprob
            probs = torch.softmax(next_token_logits, dim=-1)
            logprob = torch.log(probs[token_id]).item()

            sampled_token_ids[request_id] = token_id
            logprobs[request_id] = logprob

        return sampled_token_ids, logprobs

    def _organize_kv_caches(
        self,
        new_past_key_values_list: list[list[tuple[torch.Tensor, torch.Tensor]]] | None,
        request_ids: list[str],
    ) -> dict[str, list[tuple[torch.Tensor, torch.Tensor]]]:
        """
        整理 KV Cache 输出

        Args:
            new_past_key_values_list: 新的 KV cache 列表
            request_ids: 请求 ID 列表

        Returns:
            字典格式的 KV cache
        """
        kv_caches: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}

        if new_past_key_values_list is None:
            return kv_caches

        for past_kv, request_id in zip(new_past_key_values_list, request_ids, strict=False):
            if past_kv is not None:
                kv_caches[request_id] = past_kv

        return kv_caches
