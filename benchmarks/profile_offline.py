"""Mini-VLLM 离线步级剖析工具；不改变 compare_offline.py 的报告格式。

与 compare_offline.py 使用同一份负载与 SchedulerConfig，但逐步记录
schedule / execute / update 的墙钟，并按 pure decode / mixed / pure prefill
分类统计。可选用 torch.profiler 抓取单个 step 的 kernel 归属。

示例：
    .venv/bin/python benchmarks/profile_offline.py \
        --model /path/to/Qwen-1_8B/snapshot \
        --workload /tmp/qwen-quick.json \
        --rounds 2 --profile-step 1 --output /tmp/profile.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch
from compare_offline import validate_workload  # type: ignore[import-not-found]


def _build_engine(
    model_path: str,
    max_model_len: int,
    max_num_seqs: int,
    max_num_batched_tokens: int,
    num_gpu_blocks: int,
) -> tuple[Any, Any]:
    from minivllm.engine import Engine
    from minivllm.loader import load_model
    from minivllm.scheduler import SchedulerConfig

    model = load_model(model_path, device="cuda", dtype=torch.float16)
    scheduler_config = SchedulerConfig(
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        num_gpu_blocks=num_gpu_blocks,
        eos_token_id=None,
    )
    engine = Engine(
        model,
        scheduler_config=scheduler_config,
        model_config=model.config,
        device="cuda",
    )
    return engine, model


def _make_requests(requests: list[dict[str, Any]], max_tokens: int | None = None) -> list[Any]:
    from minivllm.sequence import GenerationRequest

    return [
        GenerationRequest(
            prompt="",
            prompt_token_ids=torch.tensor(item["prompt_token_ids"], dtype=torch.long),
            max_tokens=max_tokens if max_tokens is not None else item["max_tokens"],
            temperature=0.0,
        )
        for item in requests
    ]


def _step_kind(plan: Any) -> str:
    if plan.num_prefill_tokens and plan.num_decode_tokens:
        return "mixed"
    if plan.num_prefill_tokens:
        return "pure_prefill"
    return "pure_decode"


def _summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for kind in ("pure_decode", "mixed", "pure_prefill"):
        values = [record["total_s"] for record in records if record["kind"] == kind]
        if not values:
            continue
        summary[kind] = {
            "steps": len(values),
            "median_ms": statistics.median(values) * 1000,
            "mean_ms": statistics.mean(values) * 1000,
            "min_ms": min(values) * 1000,
            "max_ms": max(values) * 1000,
        }
    return summary


def _run_round(
    engine: Any,
    requests: list[dict[str, Any]],
    profile_step: int | None = None,
) -> tuple[list[dict[str, Any]], float, dict[str, Any] | None, list[str]]:
    """复刻 Engine.step 的 schedule/execute/update，并逐步计时。"""
    generation_requests = _make_requests(requests)
    for request in generation_requests:
        engine.add_request(request)

    records: list[dict[str, Any]] = []
    profiled: dict[str, Any] | None = None
    started = time.perf_counter()

    while engine.has_unfinished:
        s0 = time.perf_counter()
        plan = engine.scheduler.schedule()
        s1 = time.perf_counter()
        if plan.is_empty:
            raise RuntimeError("调度器返回空计划但仍有未完成请求")

        t0 = s1
        if profile_step is not None and len(records) + 1 == profile_step:
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as profiler:
                output = engine.model_runner.execute(plan, engine.scheduler.running)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            key_averages = profiler.key_averages()
            profiled = {
                "step": profile_step,
                "kind": _step_kind(plan),
                "cuda_time_total_ms": sum(event.self_device_time_total for event in key_averages)
                / 1000,
                "cpu_time_total_ms": sum(event.self_cpu_time_total for event in key_averages)
                / 1000,
                "top_cuda": [
                    {
                        "name": event.key,
                        "cuda_ms": event.self_device_time_total / 1000,
                        "cpu_ms": event.self_cpu_time_total / 1000,
                        "calls": event.count,
                    }
                    for event in sorted(
                        profiler.key_averages(),
                        key=lambda item: item.self_device_time_total,
                        reverse=True,
                    )[:20]
                ],
                "item_calls": sum(
                    event.count for event in profiler.key_averages() if event.key == "aten::item"
                ),
                "stream_sync_calls": sum(
                    event.count
                    for event in profiler.key_averages()
                    if event.key == "cudaStreamSynchronize"
                ),
                "kernel_launch_calls": sum(
                    event.count
                    for event in profiler.key_averages()
                    if event.key == "cudaLaunchKernel"
                ),
            }
        else:
            output = engine.model_runner.execute(plan, engine.scheduler.running)
            torch.cuda.synchronize()
            t1 = time.perf_counter()

        t2 = time.perf_counter()
        engine.scheduler.update_from_output(plan, output)
        t3 = time.perf_counter()

        records.append(
            {
                "kind": _step_kind(plan),
                "prefill_tokens": plan.num_prefill_tokens,
                "decode_tokens": plan.num_decode_tokens,
                "sequences": len(plan.scheduled_requests),
                "schedule_s": s1 - s0,
                "execute_s": t1 - t0,
                "update_s": t3 - t2,
                "total_s": t3 - s0,
            }
        )

    elapsed = time.perf_counter() - started
    return records, elapsed, profiled, [request.request_id for request in generation_requests]


def _dump_tokens(
    engine: Any, requests: list[dict[str, Any]], request_ids: list[str], path: Path
) -> None:
    payload = []
    for index, item in enumerate(requests):
        sequence = engine.get_sequence(request_ids[index])
        if sequence is None:
            raise RuntimeError(f"请求 {index} 找不到完成的 Sequence")
        payload.append(
            {
                "index": index,
                "prompt_len": len(item["prompt_token_ids"]),
                "max_tokens": item["max_tokens"],
                "generated_token_ids": sequence.generated_token_ids,
            }
        )
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="本地模型 snapshot 目录")
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument(
        "--profile-step", type=int, default=None, help="对第 N 个计时 step 做 torch.profiler"
    )
    parser.add_argument("--dump-tokens", type=Path, help="输出每条序列的 token IDs")
    parser.add_argument("--output", type=Path, help="可选的结果 JSON 路径")
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--max-num-batched-tokens", type=int, default=2048)
    parser.add_argument("--num-gpu-blocks", type=int, default=1024)
    parser.add_argument("--no-warmup", action="store_true", help="跳过正式计时前的整轮预热")
    args = parser.parse_args()

    workload = json.loads(args.workload.read_text(encoding="utf-8"))
    requests = validate_workload(workload, args.max_model_len)
    engine, model = _build_engine(
        args.model,
        args.max_model_len,
        args.max_num_seqs,
        args.max_num_batched_tokens,
        args.num_gpu_blocks,
    )

    # 预热：单请求 1 token + 一整轮默认负载，覆盖最大 batch、混合步和不同 block 数。
    engine.generate_batch(_make_requests([requests[0]], max_tokens=1))
    if not args.no_warmup:
        _run_round(engine, requests)

    rounds: list[dict[str, Any]] = []
    profiled: dict[str, Any] | None = None
    last_request_ids: list[str] = []
    for index in range(args.rounds):
        records, elapsed, profile, last_request_ids = _run_round(
            engine, requests, profile_step=args.profile_step if index == 0 else None
        )
        if profile is not None:
            profiled = profile
        output_tokens = sum(item["max_tokens"] for item in requests)
        rounds.append(
            {
                "round": index + 1,
                "elapsed_seconds": elapsed,
                "output_tokens_per_second": output_tokens / elapsed,
                "steps": len(records),
                "summary": _summarize(records),
                "per_step": records,
            }
        )
        print(
            f"第 {index + 1}/{args.rounds} 轮：{elapsed:.3f}s，"
            f"{output_tokens / elapsed:.2f} tok/s，{len(records)} steps",
            file=sys.stderr,
            flush=True,
        )

    if args.dump_tokens:
        # 用最后一轮完成的序列 dump；Engine.finished 会保留它们。
        _dump_tokens(engine, requests, last_request_ids, args.dump_tokens)

    report = {
        "model": args.model,
        "workload": str(args.workload),
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "num_gpu_blocks": args.num_gpu_blocks,
        "model_class": type(model).__name__,
        "rounds": rounds,
        "profile": profiled,
    }
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps({k: v for k, v in report.items() if k != "rounds"}, indent=2, ensure_ascii=False)
    )
    for item in rounds:
        print(json.dumps({"round": item["round"], "summary": item["summary"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
