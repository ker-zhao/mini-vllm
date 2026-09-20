"""单卡多进程模拟张量并行的验证脚本。

用 torchrun 拉起 N 个进程（都落在同一张卡上，靠 gloo 通信），对真实模型做
端到端验证：

- ``--mode forward``：跑一次 2-D 前向，把 all-gather 后的全量 logits 存盘。
  同时校验各 rank 分片能拼回完整词表、且各 rank 看到的 logits 完全一致。
- ``--mode generate``：走完整的 Engine 生成路径（PagedAttention + Triton kernel
  + 采样同步），跑 greedy 生成并存下 token 序列。

``--mode generate`` 是最强的验证：它同时覆盖了权重切分、逐层 all-reduce、
KV cache 的 head 切分、logits all-gather 与「driver 采样后广播」这套控制流。

用法::

    torchrun --standalone --nproc_per_node=2 scripts/tp_smoke_test.py \\
        --model /path/to/qwen-1.8B --device cuda:0 --backend gloo \\
        --mode generate --num-tokens 16 --dump /tmp/tp2_tokens.pt

注意：NCCL 会拒绝两个 rank 落在同一张卡上（``Duplicate GPU detected``），
所以单卡模拟必须用 gloo。gloo 跑通**不代表** NCCL 路径已被验证。
"""

import argparse
import os
import sys
from datetime import timedelta

import torch
import torch.distributed as dist


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="显式 cuda:N 是绝对设备，所有 rank 都用它（单卡模拟的关键）",
    )
    parser.add_argument("--backend", default="gloo")
    parser.add_argument("--mode", choices=["forward", "generate"], default="forward")
    parser.add_argument("--prompt-tokens", type=int, default=8)
    parser.add_argument("--num-tokens", type=int, default=16, help="generate 模式生成多少 token")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dump", default=None, help="把结果存到该路径（仅 rank 0）")
    parser.add_argument(
        "--dump-input-ids", default=None, help="把输入 token ids 存到该路径（仅 rank 0）"
    )
    return parser.parse_args()


def build_input_ids(num_tokens: int, seed: int, device: str) -> torch.Tensor:
    """构造确定性的输入，供各 rank 与 TP=1 对比时使用同一批 token"""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(0, 1000, (num_tokens,), generator=generator).to(device)


def main() -> int:
    args = parse_args()

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    world_size = int(os.environ["WORLD_SIZE"])

    from minillm.distributed.context import TPContext, destroy_distributed
    from minillm.distributed.switch import set_tp_context
    from minillm.distributed.switch import tp_size as current_tp_size
    from minillm.model_loader import load_model
    from minillm.utils.device_utils import resolve_device

    device = resolve_device(args.device, local_rank)
    if device.startswith("cuda"):
        torch.cuda.set_device(device)

    dist.init_process_group(
        backend=args.backend,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=300),
    )

    ctx = TPContext(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        backend=args.backend,
        device=device,
    )
    set_tp_context(ctx)

    def log(msg: str) -> None:
        print(f"[rank {rank}] {msg}", flush=True)

    log(f"device={device} backend={args.backend} tp_size={current_tp_size()} mode={args.mode}")

    model = load_model(args.model, device=device, tp_rank=rank, tp_size=world_size)
    local_params = sum(p.numel() for p in model.parameters())
    total_params = torch.tensor([local_params], dtype=torch.long)
    dist.all_reduce(total_params)
    log(f"local params = {local_params:,} | sum over ranks = {total_params.item():,}")

    input_ids = build_input_ids(args.prompt_tokens, args.seed, device)

    if args.mode == "forward":
        payload = run_forward(model, input_ids, log)
    else:
        payload = run_generate(
            model=model,
            input_ids=input_ids,
            device=device,
            num_tokens=args.num_tokens,
            log=log,
        )

    if rank == 0:
        if args.dump:
            torch.save(payload, args.dump)
            log(f"结果已写入 {args.dump}")
        if args.dump_input_ids:
            torch.save(input_ids.cpu(), args.dump_input_ids)
            log(f"input_ids 已写入 {args.dump_input_ids}")

    destroy_distributed()
    log("✓ 优雅退出完成")
    return 0


def run_forward(model, input_ids: torch.Tensor, log) -> torch.Tensor:
    """2-D 前向（传统 KV cache 路径），返回 all-gather 后的全量 logits"""
    from minillm.distributed.comm import all_gather_last_dim

    with torch.no_grad():
        logits, _ = model(input_ids.unsqueeze(0))

    log(f"local logits shape = {tuple(logits.shape)}")
    local_last = logits[0, -1, :].float()
    full = all_gather_last_dim(local_last.unsqueeze(0))

    # 各 rank 都必须拿到完全相同的全量 logits
    reference = full.clone()
    dist.broadcast(reference, src=0)
    if not torch.equal(full, reference):
        raise AssertionError("all-gather 后各 rank 的 logits 不一致")
    log("✓ all-gather 后各 rank 的 logits 完全一致")

    return full[0].cpu()


def run_generate(model, input_ids: torch.Tensor, device: str, num_tokens: int, log) -> torch.Tensor:
    """走完整 Engine 生成路径（PagedAttention + 采样同步），返回生成的 token 序列"""
    from minillm.engine import Engine
    from minillm.generation.request import GenerationRequest
    from minillm.scheduler import SchedulerConfig

    engine = Engine(
        model,
        scheduler_config=SchedulerConfig(max_num_seqs=4, max_model_len=2048),
        device=device,
        model_config=model.config,
    )

    request = GenerationRequest(
        prompt="",
        prompt_token_ids=input_ids,
        max_tokens=num_tokens,
        temperature=0.0,  # greedy：与 TP=1 逐 token 可比
    )
    sequence = engine.generate(request)

    tokens = sequence.generated_token_ids
    log(f"generated {len(tokens)} tokens: {tokens}")
    return torch.tensor(tokens, dtype=torch.long)


if __name__ == "__main__":
    sys.exit(main())
