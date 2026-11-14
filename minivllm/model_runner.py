"""第 5/8 步：ModelRunner —— 一次前向怎么组装

前置阅读：scheduler.py

输入是调度结果（算谁、各算多少 token），输出是每个序列新采样的 token。
两条执行路径对应两种 cache 组织方式，并排对照着读：

- `_run_paged`：所有序列拼成一个扁平 batch，KV 从分页池里读写（Qwen1）
- `_run_kv_cache`：每序列一份连续 cache，只能逐个前向（Qwen3.5 的 GDN 层）

不变量：
  1. paged 路径由模型在 lm_head 前选出每个序列最后一个 token 的 hidden state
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

        # scheduler 保证 scheduled_requests 中 decode 在前、prefill 在后。
        decode_query_count = plan.num_decode_tokens
        max_prefill_query_len = max(
            (s.num_new_tokens for s in plan.scheduled_requests[decode_query_count:]),
            default=0,
        )

        # 走分页路径的模型（Qwen1）其 forward 额外接受分页张量
        paged_forward = cast(SupportsPagedForward, self.model)
        with torch.no_grad():
            logits, _ = paged_forward(
                input_ids,
                past_key_values=past_key_values,
                block_tables=block_tables,
                context_lens=context_lens,
                cu_seqlens=cu_seqlens,
                use_cache=False,
                last_token_logits=True,
                decode_query_count=decode_query_count,
                max_prefill_query_len=max_prefill_query_len,
            )

        # 模型已在 lm_head 前选出每条序列最后一个 token，logits 为 [B, vocab]。
        request_ids = [s.request_id for s in plan.scheduled_requests]
        tokens, logprobs = self._sample(logits, request_ids, running)
        return ModelRunnerOutput(sampled_token_ids=tokens, logprobs=logprobs)

    def _paged_inputs(
        self, plan: SchedulerOutput, running: dict[str, Sequence]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """把各序列的输入拼成 kernel 期望的四个张量。

        Returns:
            (input_ids[总token], block_tables[B, max_blocks],
             context_lens[B], cu_seqlens[B+1])
        """
        input_ids_per_seq: list[torch.Tensor] = []
        block_ids_per_seq: list[list[int]] = []
        context_lens: list[int] = []
        lengths: list[int] = []

        for scheduled in plan.scheduled_requests:
            sequence = running[scheduled.request_id]
            if sequence.block_table is None:
                raise RuntimeError(f"{scheduled.request_id} 没有 block_table（paged 模式）")

            if sequence.is_prefill:
                # prefill：整个 prompt 一起算，cache 里还没有它的 KV
                token_ids = sequence.prompt_token_ids
                context_lens.append(0)
            else:
                # decode：只算上一步生成的那个 token，它要 attend 到此前所有 KV
                token_ids = torch.tensor([sequence.generated_token_ids[-1]], dtype=torch.long)
                context_lens.append(sequence.num_computed_tokens)

            input_ids_per_seq.append(token_ids)
            block_ids_per_seq.append(sequence.block_table.block_ids)
            lengths.append(scheduled.num_new_tokens)

        # 先在 CPU 拼好，再每类只做一次 H2D；避免逐序列的小拷贝和隐式同步。
        input_ids = torch.cat(input_ids_per_seq, dim=0).to(self.device)

        # 宽度向上取整到 16：Triton 会按整数参数的整除性做特化，宽度每变一次
        # 都可能触发新编译；固定为 16 的倍数可避免稳态下的重编译尖峰。
        max_blocks = max(len(ids) for ids in block_ids_per_seq)
        max_blocks = max(16, ((max_blocks + 15) // 16) * 16)
        block_tables_cpu = torch.full((len(block_ids_per_seq), max_blocks), -1, dtype=torch.int32)
        for row, block_ids in enumerate(block_ids_per_seq):
            block_tables_cpu[row, : len(block_ids)] = torch.tensor(block_ids, dtype=torch.int32)
        block_tables = block_tables_cpu.to(self.device)

        cu_seqlens_cpu = torch.zeros(len(lengths) + 1, dtype=torch.int32)
        cu_seqlens_cpu[1:] = torch.tensor(lengths, dtype=torch.int32).cumsum(0)

        return (
            input_ids,
            block_tables,
            torch.tensor(context_lens, dtype=torch.int32).to(self.device),
            cu_seqlens_cpu.to(self.device),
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

        tokens, logprobs = self._sample(torch.stack(rows, dim=0), request_ids, running)
        return ModelRunnerOutput(
            sampled_token_ids=tokens,
            logprobs=logprobs,
            new_past_key_values=new_past_key_values,
        )

    # ---- 采样 ------------------------------------------------------------

    def _sample(
        self, logits: torch.Tensor, request_ids: list[str], running: dict[str, Sequence]
    ) -> tuple[dict[str, int], dict[str, float]]:
        """对一个 batch 的 logits ``[B, vocab]`` 采样。

        张量并行下各 rank 只持有一部分词表，先 all-gather 拼回全量；随后只有
        driver 真正采样，再把结果广播出去——各进程的 RNG 状态不同，独立采样会
        得到不同 token。

        所有请求都是 greedy 时走批量路径：一次 argmax、一次 log_softmax/gather，
        最后才把结果转成 Python 标量，避免逐序列同步。
        """
        if use_tp():
            logits = all_gather_last_dim(logits)  # [B, vocab]
            if not is_driver():
                return self._broadcast_samples({}, {}, request_ids, logits.device)

        logits = logits.float()
        if all(running[rid].request.temperature == 0.0 for rid in request_ids):
            token_tensor = Sampler.greedy_sample_batch(logits)
            logprob_tensor = (
                torch.log_softmax(logits, dim=-1).gather(1, token_tensor[:, None]).squeeze(1)
            )
            tokens = dict(zip(request_ids, token_tensor.tolist(), strict=True))
            logprobs = dict(zip(request_ids, logprob_tensor.tolist(), strict=True))
        else:
            tokens = {}
            logprobs = {}
            for index, request_id in enumerate(request_ids):
                tokens[request_id], logprobs[request_id] = self._sample_one(
                    logits[index], running[request_id]
                )

        if use_tp():
            tokens, logprobs = self._broadcast_samples(tokens, logprobs, request_ids, logits.device)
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
