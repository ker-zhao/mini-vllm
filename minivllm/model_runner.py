"""第 5/8 步：ModelRunner —— 一次前向怎么组装

前置阅读：scheduler.py

输入是调度结果（算谁、各算多少 token），输出是每个序列新采样的 token。
两条执行路径对应两种 cache 组织方式，并排对照着读：

- `_run_paged`：所有序列拼成一个扁平 batch，KV 从分页池里读写（Qwen1）
- `_run_kv_cache`：每序列一份连续 cache，只能逐个前向（Qwen3.5 的 GDN 层）

不变量：
  1. paged 路径每个序列只取自己那段最后一个 token 的 logits 来采样
  2. decode 时 `context_lens` 用 `Sequence.num_computed_tokens`，不是"已缓存 +1"
  3. 张量并行下只有 driver 真正采样，其余 rank 等广播
"""

import logging
from dataclasses import dataclass, field
from typing import cast

import torch

from minivllm.distributed.comm import all_gather_last_dim, broadcast_tensor
from minivllm.distributed.switch import is_driver, use_tp
from minivllm.models.base_model import BaseModel, PastKeyValues, SupportsPagedForward
from minivllm.sampler import Sampler
from minivllm.scheduler import SchedulerOutput
from minivllm.sequence import Sequence

logger = logging.getLogger(__name__)

__all__ = ["ModelRunner", "ModelRunnerOutput"]


@dataclass
class ModelRunnerOutput:
    """一次 execute 的结果。

    Attributes:
        sampled_token_ids: {request_id: 采样出的 token}
        logprobs: {request_id: 该 token 的 log 概率}
        new_past_key_values: {request_id: 更新后的 KV cache}（仅传统路径非空）
    """

    sampled_token_ids: dict[str, int]
    logprobs: dict[str, float]
    new_past_key_values: dict[str, PastKeyValues] = field(default_factory=dict)


class ModelRunner:
    """批次组装 + 前向 + 采样。"""

    def __init__(self, model: BaseModel, device: str = "cuda", block_manager=None):
        self.model = model
        self.device = device
        self.block_manager = block_manager

    def execute(self, plan: SchedulerOutput, running: dict[str, Sequence]) -> ModelRunnerOutput:
        """执行一步。

        Args:
            plan: 本轮要算的序列
            running: 当前 running 序列（`Scheduler.running`）
        """
        if plan.is_empty:
            return ModelRunnerOutput(sampled_token_ids={}, logprobs={})

        if self.block_manager is not None:
            return self._run_paged(plan, running)
        return self._run_kv_cache(plan, running)

    # ---- PagedAttention 路径 ---------------------------------------------

    def _run_paged(self, plan: SchedulerOutput, running: dict[str, Sequence]) -> ModelRunnerOutput:
        """一次性把所有序列拼成扁平 batch（`[总 token 数, hidden]`）前向。"""
        input_ids, block_tables, context_lens, cu_seqlens = self._paged_inputs(plan, running)

        # 每层一对 (key_cache, value_cache)，全部序列共享同一块物理池
        key_cache, value_cache = self.block_manager.get_all_kv_cache()
        past_key_values = [(key_cache[i], value_cache[i]) for i in range(key_cache.shape[0])]

        # 走分页路径的模型（Qwen1）其 forward 额外接受四个分页张量
        paged_forward = cast(SupportsPagedForward, self.model)
        with torch.no_grad():
            logits, _ = paged_forward(
                input_ids,
                past_key_values=past_key_values,
                block_tables=block_tables,
                context_lens=context_lens,
                cu_seqlens=cu_seqlens,
                use_cache=False,
            )

        # 每个序列只取最后一个 token 的 logits 来采样
        rows = []
        offset = 0
        for scheduled in plan.scheduled_requests:
            end = offset + scheduled.num_new_tokens
            rows.append(logits[end - 1].float())
            offset = end

        request_ids = [s.request_id for s in plan.scheduled_requests]
        tokens, logprobs = self._sample(rows, request_ids, running)
        return ModelRunnerOutput(sampled_token_ids=tokens, logprobs=logprobs)

    def _paged_inputs(
        self, plan: SchedulerOutput, running: dict[str, Sequence]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """把各序列的输入拼成 kernel 期望的四个张量。

        Returns:
            (input_ids[总token], block_tables[B, max_blocks],
             context_lens[B], cu_seqlens[B+1])
        """
        input_ids_per_seq = []
        block_ids_per_seq = []
        context_lens = []

        for scheduled in plan.scheduled_requests:
            sequence = running[scheduled.request_id]
            if sequence.block_table is None:
                raise RuntimeError(f"{scheduled.request_id} 没有 block_table（paged 模式）")

            if sequence.is_prefill:
                # prefill：整个 prompt 一起算，cache 里还没有它的 KV
                token_ids = sequence.prompt_token_ids.to(self.device)
                context_lens.append(0)
            else:
                # decode：只算上一步生成的那个 token，它要 attend 到此前所有 KV
                token_ids = torch.tensor(
                    [sequence.generated_token_ids[-1]], dtype=torch.long, device=self.device
                )
                context_lens.append(sequence.num_computed_tokens)

            input_ids_per_seq.append(token_ids)
            block_ids_per_seq.append(sequence.block_table.block_ids)

        input_ids = torch.cat(input_ids_per_seq, dim=0)

        max_blocks = max(len(ids) for ids in block_ids_per_seq)
        block_tables = torch.full(
            (len(block_ids_per_seq), max_blocks), -1, dtype=torch.long, device=self.device
        )
        for row, block_ids in enumerate(block_ids_per_seq):
            block_tables[row, : len(block_ids)] = torch.tensor(
                block_ids, dtype=torch.long, device=self.device
            )

        lengths = [s.num_new_tokens for s in plan.scheduled_requests]
        cu_seqlens = torch.zeros(len(lengths) + 1, dtype=torch.int32, device=self.device)
        cu_seqlens[1:] = torch.tensor(lengths, dtype=torch.int32, device=self.device).cumsum(0)

        return (
            input_ids,
            block_tables,
            torch.tensor(context_lens, dtype=torch.long, device=self.device),
            cu_seqlens,
        )

    # ---- 传统 KV cache 路径 ----------------------------------------------

    def _run_kv_cache(
        self, plan: SchedulerOutput, running: dict[str, Sequence]
    ) -> ModelRunnerOutput:
        """逐个序列前向：传统 cache 是每序列一份连续张量，无法拼成一个 batch。"""
        rows = []
        request_ids = []
        new_past_key_values: dict[str, PastKeyValues] = {}

        for scheduled in plan.scheduled_requests:
            sequence = running[scheduled.request_id]

            if sequence.is_prefill:
                input_ids = sequence.prompt_token_ids.unsqueeze(0).to(self.device)
                past = None
            else:
                input_ids = torch.tensor(
                    [[sequence.generated_token_ids[-1]]], dtype=torch.long, device=self.device
                )
                past = sequence.past_key_values

            with torch.no_grad():
                logits, past_out = self.model(input_ids, past_key_values=past, use_cache=True)

            rows.append(logits[0, -1].float())
            request_ids.append(sequence.request_id)
            if past_out is not None:
                new_past_key_values[sequence.request_id] = past_out

        tokens, logprobs = self._sample(rows, request_ids, running)
        return ModelRunnerOutput(
            sampled_token_ids=tokens,
            logprobs=logprobs,
            new_past_key_values=new_past_key_values,
        )

    # ---- 采样 ------------------------------------------------------------

    def _sample(
        self, rows: list[torch.Tensor], request_ids: list[str], running: dict[str, Sequence]
    ) -> tuple[dict[str, int], dict[str, float]]:
        """对每个序列的 logits 行采样。

        张量并行下各 rank 只持有一部分词表，先 all-gather 拼回全量；随后只有
        driver 真正采样，再把结果广播出去——各进程的 RNG 状态不同，独立采样会
        得到不同 token。
        """
        device = rows[0].device
        if use_tp():
            stacked = torch.stack(rows, dim=0)  # [num_reqs, vocab / tp]
            rows = list(all_gather_last_dim(stacked))  # [num_reqs, vocab]

        tokens: dict[str, int] = {}
        logprobs: dict[str, float] = {}
        for row, request_id in zip(rows, request_ids, strict=True):
            sequence = running[request_id]
            if use_tp() and not is_driver():
                continue  # follower 等 driver 广播
            tokens[request_id], logprobs[request_id] = self._sample_one(row, sequence)

        if use_tp():
            tokens, logprobs = self._broadcast_samples(tokens, logprobs, request_ids, device)
        return tokens, logprobs

    def _sample_one(self, logits: torch.Tensor, sequence: Sequence) -> tuple[int, float]:
        """贪心 / 温度 / top-k / top-p 采样，并返回该 token 的 log 概率。"""
        request = sequence.request
        token_id = Sampler.sample(
            logits,
            temperature=request.temperature,
            top_k=request.top_k,
            top_p=request.top_p,
        )
        logprob = torch.log_softmax(logits, dim=-1)[token_id].item()
        return token_id, logprob

    @staticmethod
    def _broadcast_samples(
        tokens: dict[str, int],
        logprobs: dict[str, float],
        request_ids: list[str],
        device: torch.device,
    ) -> tuple[dict[str, int], dict[str, float]]:
        """把 driver 的采样结果广播给所有 rank。"""
        token_tensor = torch.tensor(
            [tokens.get(rid, 0) for rid in request_ids], dtype=torch.long, device=device
        )
        logprob_tensor = torch.tensor(
            [logprobs.get(rid, 0.0) for rid in request_ids], dtype=torch.float32, device=device
        )
        broadcast_tensor(token_tensor)
        broadcast_tensor(logprob_tensor)
        return (
            dict(zip(request_ids, token_tensor.tolist(), strict=True)),
            dict(zip(request_ids, logprob_tensor.tolist(), strict=True)),
        )
