"""ModelRunner：把调度器给出的批次变成一次前向 + 一次采样。

输入是 `SchedulerOutput`（本步要算哪些序列、各算多少 token）与 running 序列字典；
输出是 `ModelRunnerOutput`（每个序列新采样的 token 与更新后的 KV cache）。
"""

import logging
from dataclasses import dataclass, field

import torch

from minillm.distributed.comm import all_gather_last_dim, broadcast_tensor
from minillm.distributed.switch import is_driver, use_tp
from minillm.models.base_model import BaseModel, PastKeyValues
from minillm.sampler import Sampler
from minillm.scheduler import SchedulerOutput
from minillm.sequence import Sequence

logger = logging.getLogger(__name__)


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
    kv_caches: dict[str, PastKeyValues] = field(default_factory=dict)

    @property
    def num_requests(self) -> int:
        """处理的请求数量"""
        return len(self.sampled_token_ids)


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
    - 支持 Paged Attention 和传统 KV cache 两种模式
    """

    def __init__(self, model: BaseModel, device: str = "cuda", block_manager=None):
        """
        Args:
            model: 语言模型
            device: 设备（cuda/cpu）
            block_manager: BlockManager 实例（用于 Paged Attention）
        """
        self.model = model
        self.device = device
        self.sampler = Sampler()
        self.block_manager = block_manager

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

        # 检查是否使用 Paged Attention
        use_paged_attention = self.block_manager is not None and all(
            seq.block_table is not None for seq in running_sequences.values()
        )

        if use_paged_attention:
            # 使用 Paged Attention 路径
            return self._execute_with_paged_attention(scheduler_output)
        # 使用传统 KV cache 路径
        return self._execute_with_traditional_cache(scheduler_output)

    def _execute_with_traditional_cache(
        self, scheduler_output: SchedulerOutput
    ) -> ModelRunnerOutput:
        """传统 KV cache 执行路径"""
        # 1. 准备批量输入
        batch_input_ids, batch_past_key_values, request_ids = self._prepare_batch_inputs(
            scheduler_output
        )

        # 2. 模型前向传播
        with torch.no_grad():
            logits, new_past_key_values = self._forward_batch(
                batch_input_ids, batch_past_key_values
            )

        # 3. 批量采样（传递 running_sequences 以获取采样参数）
        sampled_token_ids, logprobs = self._sample_batch(
            logits, request_ids, self.running_sequences
        )

        # 4. 整理 KV Cache
        kv_caches = self._organize_kv_caches(new_past_key_values, request_ids)

        return ModelRunnerOutput(
            sampled_token_ids=sampled_token_ids,
            logprobs=logprobs,
            kv_caches=kv_caches,
        )

    def _execute_with_paged_attention(self, scheduler_output: SchedulerOutput) -> ModelRunnerOutput:
        """Paged Attention 执行路径"""
        request_ids = [req.request_id for req in scheduler_output.scheduled_requests]

        # 1. 准备 Paged Attention 输入
        (
            batch_input_ids,
            block_tables,
            context_lens,
            cu_seqlens,
        ) = self._prepare_paged_attention_inputs(scheduler_output, request_ids)

        # 2. 获取物理 KV cache
        key_cache, value_cache = self.block_manager.get_all_kv_cache()

        # 3. 准备 past_key_values（每层都是 (key_cache, value_cache)）
        num_layers = key_cache.shape[0]
        past_key_values = [(key_cache[i], value_cache[i]) for i in range(num_layers)]

        # 4. 模型前向传播（使用 Paged Attention）
        with torch.no_grad():
            logits = self.model(
                batch_input_ids,
                past_key_values=past_key_values,
                block_tables=block_tables,
                context_lens=context_lens,
                cu_seqlens=cu_seqlens,
                use_cache=False,  # Paged Attention 不需要返回 KV cache
            )

        # 3. 批量采样
        if isinstance(logits, tuple):
            logits = logits[0]  # 如果返回 (logits, None)

        # 将 logits 转换为列表格式
        logits_list = []
        token_idx = 0
        for scheduled_req in scheduler_output.scheduled_requests:
            num_tokens = scheduled_req.num_tokens

            # 获取该序列的 logits
            seq_logits = logits[token_idx : token_idx + num_tokens]
            logits_list.append(seq_logits.unsqueeze(0))  # [1, num_tokens, vocab_size]
            token_idx += num_tokens

        sampled_token_ids, logprobs = self._sample_batch(
            logits_list, request_ids, self.running_sequences
        )

        return ModelRunnerOutput(
            sampled_token_ids=sampled_token_ids,
            logprobs=logprobs,
            kv_caches={},  # Paged Attention 不返回传统 KV cache
        )

    def _prepare_paged_attention_inputs(
        self, scheduler_output: SchedulerOutput, request_ids: list[str]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        准备 Paged Attention 的输入

        Returns:
            (input_ids, block_tables, context_lens, cu_seqlens)
        """
        batch_input_ids_list = []
        block_tables_list = []
        context_lens_list = []
        num_tokens_per_seq = []

        for scheduled_req in scheduler_output.scheduled_requests:
            request_id = scheduled_req.request_id
            sequence = self.running_sequences[request_id]

            # Paged Attention 模式下调度器保证序列已分配 block table
            block_table = sequence.block_table
            if block_table is None:
                raise RuntimeError(f"Sequence {request_id} has no block table (paged attention)")

            # 准备 input_ids
            if sequence.is_prefill:
                # Prefill: 使用完整 prompt
                input_ids = sequence.prompt_token_ids
                # 确保在正确的设备上
                if not isinstance(input_ids, torch.Tensor):
                    input_ids = torch.tensor(input_ids, dtype=torch.long, device=self.device)
                elif input_ids.device != torch.device(self.device):
                    input_ids = input_ids.to(self.device)
                # Prefill 阶段：context_len 为 0（还没有缓存的 KV）
                context_len = 0
            else:
                # Decode: 使用最后生成的 token
                last_token_id = sequence.generated_token_ids[-1]
                input_ids = torch.tensor([last_token_id], dtype=torch.long, device=self.device)
                # Decode 阶段：context_len 为已填充的 token 数（包括 prompt + 已生成的 tokens）
                context_len = block_table.num_filled_tokens

            batch_input_ids_list.append(input_ids)
            num_tokens_per_seq.append(len(input_ids))

            # 准备 block_table
            block_tables_list.append(block_table.block_ids)

            # 准备 context_len
            context_lens_list.append(context_len)

        # 拼接所有序列的 input_ids
        batch_input_ids = torch.cat(batch_input_ids_list, dim=0).to(self.device)

        # 构建 block_tables tensor
        max_num_blocks = max(len(bt) for bt in block_tables_list)
        block_tables = torch.full(
            (len(request_ids), max_num_blocks),
            fill_value=-1,
            dtype=torch.long,
            device=self.device,
        )
        for i, block_ids in enumerate(block_tables_list):
            block_tables[i, : len(block_ids)] = torch.tensor(
                block_ids, dtype=torch.long, device=self.device
            )

        # 构建 context_lens tensor
        context_lens = torch.tensor(context_lens_list, dtype=torch.long, device=self.device)

        # 构建 cu_seqlens tensor (累积序列长度)
        cu_seqlens = torch.zeros(len(request_ids) + 1, dtype=torch.int32, device=self.device)
        for i, num_tokens in enumerate(num_tokens_per_seq):
            cu_seqlens[i + 1] = cu_seqlens[i] + num_tokens

        return batch_input_ids, block_tables, context_lens, cu_seqlens

    def _prepare_batch_inputs(
        self, scheduler_output: SchedulerOutput
    ) -> tuple[
        torch.Tensor | list[torch.Tensor],
        list[PastKeyValues | None],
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

        if all_decode:
            if len(batch_input_ids_list) > 1:
                # 所有都是 decode：可以合并成一个批次
                batch_input_ids: torch.Tensor | list[torch.Tensor] = torch.cat(
                    batch_input_ids_list, dim=0
                )  # [batch_size, 1]
            else:
                batch_input_ids = batch_input_ids_list[0]
        else:
            # 有 prefill 或长度不同：逐个处理（简化实现）
            # 未来优化：支持 variable-length batching
            batch_input_ids = batch_input_ids_list

        # batch_past_key_values 按批次内下标排列：prefill 位为 None，decode 位为真实 cache。
        # 混合批次时必须原样传给模型，否则 decode 序列会丢失历史。
        return batch_input_ids, batch_past_key_values, request_ids

    def _forward_batch(
        self,
        batch_input_ids: torch.Tensor | list[torch.Tensor],
        batch_past_key_values: list[PastKeyValues | None] | None,
    ) -> tuple[list[torch.Tensor], list[PastKeyValues | None] | None]:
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
        self,
        logits_list: list[torch.Tensor],
        request_ids: list[str],
        running_sequences: dict[str, Sequence],
    ) -> tuple[dict[str, int], dict[str, float]]:
        """
        批量采样

        Args:
            logits_list: 每个请求的 logits [1, seq_len, vocab_size]
            request_ids: 请求 ID 列表
            running_sequences: 运行中的序列字典，用于获取采样参数

        Returns:
            (sampled_token_ids, logprobs)
        """
        # 统一升到 fp32：fp16 下对 15 万维做 softmax / cumsum / log 精度不足，
        # 且 log(极小概率) 会下溢为 -inf
        rows = [logits[0, -1, :].float() for logits in logits_list]

        if use_tp():
            return self._sample_batch_tensor_parallel(rows, request_ids, running_sequences)

        sampled_token_ids: dict[str, int] = {}
        logprobs: dict[str, float] = {}
        for row, request_id in zip(rows, request_ids, strict=False):
            token_id, logprob = self._sample_request(row, request_id, running_sequences)
            sampled_token_ids[request_id] = token_id
            logprobs[request_id] = logprob

        return sampled_token_ids, logprobs

    def _sample_request(
        self,
        next_token_logits: torch.Tensor,
        request_id: str,
        running_sequences: dict[str, Sequence],
    ) -> tuple[int, float]:
        """
        对单个请求采样下一个 token。

        Args:
            next_token_logits: [vocab_size]，已升到 fp32
            request_id: 请求 ID
            running_sequences: 运行中的序列字典，用于获取采样参数

        Returns:
            (token_id, logprob)
        """
        sequence = running_sequences[request_id]
        request = sequence.request

        # 使用请求中的实际采样参数，如果没有 request 则使用默认值
        if request is not None:
            temperature = request.temperature
            top_k = request.top_k
            top_p = request.top_p
        else:
            temperature = 1.0
            top_k = -1
            top_p = 1.0

        token_id = self.sampler.sample(
            next_token_logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )

        probs = torch.softmax(next_token_logits, dim=-1)
        logprob = torch.log(probs[token_id]).item()

        return token_id, logprob

    def _sample_batch_tensor_parallel(
        self,
        rows: list[torch.Tensor],
        request_ids: list[str],
        running_sequences: dict[str, Sequence],
    ) -> tuple[dict[str, int], dict[str, float]]:
        """
        张量并行下的采样。

        各 rank 的 logits 是词表维的分片，先 all-gather 拼回全量；随后
        **只有 driver（rank 0）真正采样**，再把自己的结果广播给其它 rank。

        为什么用广播而不是各 rank 独立采样：采样走的是全局 RNG
        （``minillm.sampler`` 用的是不带 ``generator`` 的
        ``torch.multinomial``），各进程的 RNG 状态互不相同，即使 logits
        完全一致也会采出不同的 token。显式广播把"各 rank 结果一致"变成强保证，
        而不是依赖"RNG 消耗序列完全相同"这种难以维护的隐含约束。
        （vLLM 走的是后者：靠 worker 启动时统一 seed + 完全一致的消费顺序。）

        注意：``request_ids`` 的顺序由各 rank 本地 Scheduler 的调度结果决定，
        两边必须一致——这是控制流层面要保证的事（见 ``AsyncEngine._command_tick``）。
        """
        if not rows:
            return {}, {}

        local_logits = torch.stack(rows, dim=0)  # [num_reqs, vocab_size / tp]
        full_logits = all_gather_last_dim(local_logits)  # [num_reqs, vocab_size]

        num_reqs = len(request_ids)
        device = full_logits.device
        token_ids = torch.zeros(num_reqs, dtype=torch.long, device=device)
        logprobs_tensor = torch.zeros(num_reqs, dtype=torch.float32, device=device)

        if is_driver():
            for i, request_id in enumerate(request_ids):
                token_id, logprob = self._sample_request(
                    full_logits[i], request_id, running_sequences
                )
                token_ids[i] = token_id
                logprobs_tensor[i] = logprob

        broadcast_tensor(token_ids)
        broadcast_tensor(logprobs_tensor)

        return (
            dict(zip(request_ids, token_ids.tolist(), strict=True)),
            dict(zip(request_ids, logprobs_tensor.tolist(), strict=True)),
        )

    def _organize_kv_caches(
        self,
        new_past_key_values_list: list[PastKeyValues | None] | None,
        request_ids: list[str],
    ) -> dict[str, PastKeyValues]:
        """
        整理 KV Cache 输出

        Args:
            new_past_key_values_list: 新的 KV cache 列表
            request_ids: 请求 ID 列表

        Returns:
            字典格式的 KV cache
        """
        kv_caches: dict[str, PastKeyValues] = {}

        if new_past_key_values_list is None:
            return kv_caches

        for past_kv, request_id in zip(new_past_key_values_list, request_ids, strict=False):
            if past_kv is not None:
                kv_caches[request_id] = past_kv

        return kv_caches
