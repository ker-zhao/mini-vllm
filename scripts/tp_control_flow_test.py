"""张量并行的控制流验证脚本（微型随机模型，无需 checkpoint）。

验证的是**调度与控制流**，不是数值正确性（数值由
``tests/test_tp_equivalence.py`` 用真实模型覆盖）：

1. driver 提交的请求能被广播到所有 rank，各 rank 的 Scheduler 得到相同结果
2. 流式请求能正常走完并拿到 StreamEnd
3. abort 通过指令队列传播到所有 rank（而不是只改 driver 本地状态）
4. stop 能让所有 rank 在同一轮退出，不挂死在集合广播上

各 rank 用**相同的 RNG 种子**构造模型，因此权重逐位一致——这让"各 rank 的
生成结果必须相同"成为一个可断言的强条件。

用法::

    torchrun --standalone --nproc_per_node=2 scripts/tp_control_flow_test.py
"""

import os
import sys
import time
from datetime import timedelta

import torch
import torch.distributed as dist


def build_tiny_model(device: str):
    """构造一个确定性的微型模型（各 rank 权重一致）"""
    from minillm.config.model_config import ModelConfig
    from minillm.models.qwen.model import QWenLMHeadModel

    config = ModelConfig(
        model_path="/tmp/tiny",
        architecture="QWenLMHeadModel",
        model_type="qwen",
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        intermediate_size=128,
        vocab_size=128,
        max_position_embeddings=128,
    )

    torch.manual_seed(0)
    model = QWenLMHeadModel(config).to(device=device, dtype=torch.float32)
    model.eval()
    return model, config


class _DummyTokenizer:
    """AsyncEngine 只把它存起来备用，控制流测试不需要真正的分词"""

    eos_token_id = None

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        return ""


def main() -> int:
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    world_size = int(os.environ["WORLD_SIZE"])

    from minillm.async_engine import AsyncEngine, StreamEnd
    from minillm.distributed.context import TPContext, destroy_distributed
    from minillm.distributed.switch import is_driver, set_tp_context
    from minillm.engine import Engine
    from minillm.generation.request import GenerationRequest
    from minillm.scheduler import SchedulerConfig
    from minillm.utils.device_utils import resolve_device

    device = resolve_device(os.environ.get("TP_DEVICE", "cuda:0"), local_rank)
    if device.startswith("cuda"):
        torch.cuda.set_device(device)

    dist.init_process_group(
        backend=os.environ.get("TP_BACKEND", "gloo"),
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=120),
    )
    set_tp_context(
        TPContext(
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
            backend=os.environ.get("TP_BACKEND", "gloo"),
            device=device,
        )
    )

    def log(msg: str) -> None:
        print(f"[rank {rank}] {msg}", flush=True)

    model, config = build_tiny_model(device)
    engine = Engine(
        model,
        scheduler_config=SchedulerConfig(max_num_seqs=4, max_model_len=128, block_size=16),
        device=device,
        model_config=config,
    )
    async_engine = AsyncEngine(engine, _DummyTokenizer())  # type: ignore[arg-type]
    async_engine.start()
    log("engine started")

    prompt_ids = torch.arange(1, 9, dtype=torch.long, device=device)

    if is_driver():
        # ---- 1. 非流式请求，必须正常完成 ----
        futures = []
        for _ in range(3):
            request = GenerationRequest(
                prompt="", prompt_token_ids=prompt_ids, max_tokens=8, temperature=0.0
            )
            futures.append((request.request_id, async_engine.submit_request(request)))

        for request_id, future in futures:
            sequence = future.result(timeout=60)
            log(f"非流式 {request_id[:8]} 完成: reason={sequence.finish_reason}")

        # ---- 2. 流式请求，必须收到 StreamEnd ----
        stream_request = GenerationRequest(
            prompt="", prompt_token_ids=prompt_ids, max_tokens=5, temperature=0.0
        )
        token_count = 0
        end_marker = None
        for item in async_engine.submit_stream_request(stream_request):
            if isinstance(item, StreamEnd):
                end_marker = item
                break
            token_count += 1
        assert end_marker is not None, "流式请求没有收到 StreamEnd"
        log(f"流式完成: tokens={token_count} reason={end_marker.finish_reason}")

        # ---- 3. abort 必须通过指令队列传播到所有 rank ----
        # 请求与 abort 在同一次 drain 中被取出，因此该请求会在 waiting 状态被中止，
        # 时序是确定的（不依赖"跑到一半再中止"这种竞态）
        abort_request = GenerationRequest(
            prompt="", prompt_token_ids=prompt_ids, max_tokens=100, temperature=0.0
        )
        abort_future = async_engine.submit_request(abort_request)
        async_engine.abort_request(abort_request.request_id)
        aborted = abort_future.result(timeout=60)
        log(f"abort 结果: reason={aborted.finish_reason}")
        assert aborted.finish_reason == "aborted", (
            f"期望 finish_reason='aborted'，实际 {aborted.finish_reason!r}"
        )

        # 给各 rank 一点时间把 aborted 状态也走完，再停机
        time.sleep(0.2)

        # ---- 4. 停机：worker 会把 Shutdown 广播出去 ----
        async_engine.stop(timeout=30)

    else:
        # 非 driver：只等待广播过来的退出指令
        log("等待 driver 广播退出指令")
        async_engine.wait_for_shutdown()
        log("已退出生成循环")

    # ---- 5. 校验各 rank 的调度结果完全一致 ----
    finished = {
        request_id: list(sequence.generated_token_ids)
        for request_id, sequence in engine.scheduler.finished.items()
    }
    log(f"finished 序列数 = {len(finished)}")

    gathered: list[dict[str, list[int]] | None] = [None] * world_size
    dist.all_gather_object(gathered, finished)

    if rank == 0:
        reference = gathered[0]
        assert reference is not None
        for other_rank, other in enumerate(gathered):
            if other != reference:
                log(f"✗ rank {other_rank} 的调度结果与 rank 0 不一致")
                log(f"  rank 0: {sorted(reference.items())}")
                log(f"  rank {other_rank}: {sorted((other or {}).items())}")
                destroy_distributed()
                return 1
        log(f"✓ 所有 {world_size} 个 rank 的完成序列完全一致（{len(reference)} 条）")

    destroy_distributed()
    log("✓ 优雅退出完成")
    return 0


if __name__ == "__main__":
    sys.exit(main())
