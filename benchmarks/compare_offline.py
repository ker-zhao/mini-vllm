"""可复现的 Mini-VLLM / vLLM 离线批量吞吐基准；两个引擎分别在各自环境运行。

先生成一次共享负载 JSON，再分别用两个 Python 环境运行 --engine minivllm / vllm。
模型加载、预热及 JSON 读取均不计时；计时包括批量调度、模型前向和采样。
"""

import argparse
import hashlib
import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any


def create_workload(
    count: int = 16,
    min_length: int = 128,
    max_length: int = 512,
    seed: int = 0,
) -> dict[str, Any]:
    if count < 1 or min_length < 1 or max_length < min_length:
        raise ValueError("需要 count >= 1 且 1 <= min_length <= max_length")
    rng = random.Random(seed)
    requests = []
    for _ in range(count):
        prompt = [rng.randint(0, 10000) for _ in range(rng.randint(min_length, max_length))]
        requests.append(
            {"prompt_token_ids": prompt, "max_tokens": rng.randint(min_length, max_length)}
        )
    return {"seed": seed, "min_length": min_length, "max_length": max_length, "requests": requests}


def validate_workload(workload: dict[str, Any], max_model_len: int) -> list[dict[str, Any]]:
    requests = workload["requests"]
    if not requests:
        raise ValueError("负载不能为空")
    for index, request in enumerate(requests):
        prompt = request["prompt_token_ids"]
        output = request["max_tokens"]
        if not prompt or any(not isinstance(token, int) or token < 0 for token in prompt):
            raise ValueError(f"请求 {index} 的 prompt_token_ids 无效")
        if not isinstance(output, int) or output < 1 or len(prompt) + output > max_model_len:
            raise ValueError(f"请求 {index} 的上下文长度超过 {max_model_len}")
    return requests


def summarize(
    requested: list[dict[str, Any]], generated: list[int], elapsed: float
) -> dict[str, Any]:
    if len(requested) != len(generated) or elapsed <= 0:
        raise ValueError("结果数量不符或耗时无效")
    expected = [request["max_tokens"] for request in requested]
    if any(actual != target for actual, target in zip(generated, expected, strict=True)):
        raise ValueError("实际生成长度与目标不一致；此轮不能作为固定长度基准")
    input_tokens = sum(len(request["prompt_token_ids"]) for request in requested)
    output_tokens = sum(generated)
    return {
        "requests": len(requested),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "elapsed_seconds": elapsed,
        "output_tokens_per_second": output_tokens / elapsed,
    }


def synchronize_cuda() -> None:
    import torch

    torch.cuda.synchronize()


def run_minivllm(
    model_path: str,
    requests: list[dict[str, Any]],
    repeats: int,
    max_model_len: int,
    max_num_seqs: int,
    max_num_batched_tokens: int,
    num_gpu_blocks: int,
) -> tuple[str, list[dict[str, Any]]]:
    import torch

    import minivllm
    from minivllm.engine import Engine
    from minivllm.loader import load_model
    from minivllm.scheduler import SchedulerConfig
    from minivllm.sequence import GenerationRequest

    model = load_model(model_path, device="cuda", dtype=torch.float16)
    config = model.config
    scheduler = SchedulerConfig(
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        num_gpu_blocks=num_gpu_blocks,
        eos_token_id=None,
    )
    engine = Engine(model, scheduler_config=scheduler, model_config=config, device="cuda")

    def generate(batch: list[dict[str, Any]]) -> list[int]:
        inputs = [
            GenerationRequest(
                prompt="",
                prompt_token_ids=torch.tensor(item["prompt_token_ids"], dtype=torch.long),
                max_tokens=item["max_tokens"],
                temperature=0.0,
            )
            for item in batch
        ]
        sequences = engine.generate_batch(inputs)
        if any(sequence.finish_reason != "max_tokens" for sequence in sequences):
            raise RuntimeError("Mini-VLLM 的请求未按 max_tokens 结束")
        return [sequence.num_generated_tokens for sequence in sequences]

    generate([{"prompt_token_ids": requests[0]["prompt_token_ids"], "max_tokens": 1}])
    engine_name = "Mini-VLLM"
    results = []
    for index in range(repeats):
        synchronize_cuda()
        started = time.perf_counter()
        generated = generate(requests)
        synchronize_cuda()
        elapsed = time.perf_counter() - started
        results.append({"run": index + 1, **summarize(requests, generated, elapsed)})
        print(
            f"{engine_name} 第 {index + 1}/{repeats} 轮：{elapsed:.2f} 秒",
            file=sys.stderr,
            flush=True,
        )
    return getattr(minivllm, "__version__", "local source"), results


def run_vllm(
    model_path: str,
    requests: list[dict[str, Any]],
    repeats: int,
    max_model_len: int,
    max_num_seqs: int,
    max_num_batched_tokens: int,
    gpu_memory_utilization: float,
) -> tuple[str, list[dict[str, Any]]]:
    import importlib.metadata

    from vllm import LLM, SamplingParams  # type: ignore[import-not-found]

    vllm_version = importlib.metadata.version("vllm")

    llm = LLM(
        model=model_path,
        dtype="float16",
        trust_remote_code=True,
        enforce_eager=True,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        gpu_memory_utilization=gpu_memory_utilization,
        enable_prefix_caching=False,
    )

    def generate(batch: list[dict[str, Any]]) -> list[int]:
        outputs = llm.generate(
            [{"prompt_token_ids": item["prompt_token_ids"]} for item in batch],
            [
                SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=item["max_tokens"])
                for item in batch
            ],
            use_tqdm=False,
        )
        if any(len(output.outputs) != 1 for output in outputs):
            raise RuntimeError("vLLM 返回的候选数量不为 1")
        return [len(output.outputs[0].token_ids) for output in outputs]

    generate([{"prompt_token_ids": requests[0]["prompt_token_ids"], "max_tokens": 1}])
    engine_name = "vLLM"
    results = []
    for index in range(repeats):
        synchronize_cuda()
        started = time.perf_counter()
        generated = generate(requests)
        synchronize_cuda()
        elapsed = time.perf_counter() - started
        results.append({"run": index + 1, **summarize(requests, generated, elapsed)})
        print(
            f"{engine_name} 第 {index + 1}/{repeats} 轮：{elapsed:.2f} 秒",
            file=sys.stderr,
            flush=True,
        )
    return vllm_version, results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("minivllm", "vllm"))
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--create", action="store_true", help="生成共享负载，不运行引擎")
    parser.add_argument("--model", help="运行时的本地模型 snapshot 目录")
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--min-length", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--max-num-batched-tokens", type=int, default=2048)
    parser.add_argument("--num-gpu-blocks", type=int, default=1024)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    parser.add_argument("--output", type=Path, help="可选的结果 JSON 路径")
    args = parser.parse_args()
    if args.create:
        workload = create_workload(args.count, args.min_length, args.max_length, args.seed)
        validate_workload(workload, args.max_model_len)
        args.workload.write_text(json.dumps(workload), encoding="utf-8")
        print(f"保存了 {len(workload['requests'])} 条请求：{args.workload}")
        return
    if args.engine is None or args.model is None:
        parser.error("运行时必须指定 --engine 和 --model")
    if args.repeats < 1 or args.max_num_seqs < 1 or args.max_num_batched_tokens < 1:
        parser.error("repeats、max-num-seqs 和 max-num-batched-tokens 必须为正数")
    workload_bytes = args.workload.read_bytes()
    workload = json.loads(workload_bytes)
    requests = validate_workload(workload, args.max_model_len)
    if args.engine == "minivllm":
        version, runs = run_minivllm(
            args.model,
            requests,
            args.repeats,
            args.max_model_len,
            args.max_num_seqs,
            args.max_num_batched_tokens,
            args.num_gpu_blocks,
        )
    else:
        version, runs = run_vllm(
            args.model,
            requests,
            args.repeats,
            args.max_model_len,
            args.max_num_seqs,
            args.max_num_batched_tokens,
            args.gpu_memory_utilization,
        )
    report = {
        "engine": args.engine,
        "version": version,
        "model": args.model,
        "workload": str(args.workload),
        "workload_sha256": hashlib.sha256(workload_bytes).hexdigest(),
        "seed": workload["seed"],
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "num_gpu_blocks": args.num_gpu_blocks if args.engine == "minivllm" else None,
        "gpu_memory_utilization": (args.gpu_memory_utilization if args.engine == "vllm" else None),
        "dtype": "float16",
        "temperature": 0.0,
        "ignore_eos": True,
        "runs": runs,
        "median_output_tokens_per_second": statistics.median(
            run["output_tokens_per_second"] for run in runs
        ),
    }
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
