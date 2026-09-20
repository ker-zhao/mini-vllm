"""张量并行的数值等价性测试。

策略：在**子进程**里用 torchrun 拉起 2 个进程跑 TP=2（单卡上靠 gloo 模拟），
把结果 dump 到磁盘；然后在本进程里以 TP=1 跑同样的输入做对比。分两步是为了
避免 1.8B 模型在显存里同时存在 TP=1 与 TP=2 两份（3.4GB + 2×1.7GB）。

为什么单卡必须用 gloo：NCCL 运行时会拒绝两个 rank 落在同一张卡上
（``Duplicate GPU detected``），torch 层面已无该限制，但 NCCL 自身仍会报错。
**因此这些测试跑通不代表 NCCL 路径已被验证。**

已知的数值差异来源：all-reduce 的浮点求和顺序。实测 fp16 下最大绝对误差
约 1.6e-2，greedy(argmax) 的结果完全一致。
"""

import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKER_SCRIPT = REPO_ROOT / "scripts" / "tp_smoke_test.py"

# 子进程超时：TP 出错时的典型症状是挂死而非报错，必须有超时兜底
SUBPROCESS_TIMEOUT_S = 900

pytestmark = [
    pytest.mark.slow,
    pytest.mark.integration,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="张量并行测试需要 CUDA"),
]


def _run_tp2_worker(
    qwen1_model_path: str, mode: str, out_dir: Path, num_tokens: int = 16
) -> tuple[torch.Tensor, torch.Tensor]:
    """在子进程里跑一次 TP=2，返回 (结果, 输入 tokens)。

    Args:
        mode: ``forward``（比较 logits）或 ``generate``（比较 greedy token 序列）
    """
    dump = out_dir / f"tp2_{mode}.pt"
    dump_input_ids = out_dir / f"tp2_{mode}_input_ids.pt"

    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        "--nproc-per-node=2",
        str(WORKER_SCRIPT),
        "--model",
        qwen1_model_path,
        # 显式 cuda:0 是绝对设备，让两个 rank 都落在同一张卡上
        "--device",
        "cuda:0",
        "--backend",
        "gloo",
        "--mode",
        mode,
        "--seed",
        "0",
        "--prompt-tokens",
        "8",
        "--num-tokens",
        str(num_tokens),
        "--dump",
        str(dump),
        "--dump-input-ids",
        str(dump_input_ids),
    ]

    try:
        completed = subprocess.run(
            cmd,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=SUBPROCESS_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as exc:
        pytest.fail(
            f"TP=2 子进程超时（{SUBPROCESS_TIMEOUT_S}s），很可能挂死在集合通信上。\n"
            f"stdout:\n{exc.stdout}\nstderr:\n{exc.stderr}"
        )

    assert completed.returncode == 0, (
        f"TP=2 子进程失败（exit={completed.returncode}）\n"
        f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )

    assert dump.exists(), f"子进程没有产出 {dump}\nstderr:\n{completed.stderr}"
    return torch.load(dump), torch.load(dump_input_ids)


@pytest.fixture(scope="module")
def tp2_forward_dump(qwen1_model_path: str, tmp_path_factory) -> tuple[torch.Tensor, torch.Tensor]:
    out_dir = tmp_path_factory.mktemp("tp2_forward")
    return _run_tp2_worker(qwen1_model_path, "forward", out_dir)


@pytest.fixture(scope="module")
def tp2_generate_dump(qwen1_model_path: str, tmp_path_factory) -> tuple[torch.Tensor, torch.Tensor]:
    out_dir = tmp_path_factory.mktemp("tp2_generate")
    return _run_tp2_worker(qwen1_model_path, "generate", out_dir)


class TestTensorParallelEquivalence:
    def test_tp2_logits_close_to_tp1(self, qwen1_model, tp2_forward_dump):
        """TP=2 的 logits 应与 TP=1 足够接近（差异只来自 all-reduce 求和顺序）"""
        tp2_logits, input_ids = tp2_forward_dump
        input_ids = input_ids.cuda()

        with torch.no_grad():
            logits, _ = qwen1_model(input_ids.unsqueeze(0))
        tp1_logits = logits[0, -1, :].float()
        # dump 出来的是 CPU 张量，搬到同一设备再比
        tp2_logits = tp2_logits.to(tp1_logits.device)

        assert tp1_logits.shape == tp2_logits.shape

        diff = (tp1_logits - tp2_logits).abs()
        assert diff.max().item() < 5e-2, (
            f"TP=2 与 TP=1 的 logits 差异过大: max abs diff = {diff.max().item():.6f}"
        )

    def test_tp2_greedy_tokens_match_tp1(self, qwen1_model, tp2_generate_dump):
        """greedy 采样下 TP=2 与 TP=1 必须逐 token 完全一致。

        固定输入 + temperature=0 时 argmax 是确定性的；all-reduce 带来的
        1e-2 量级扰动不足以翻转 top-1，所以这里要求精确相等。
        """
        from minillm.engine import Engine
        from minillm.generation.request import GenerationRequest
        from minillm.scheduler import SchedulerConfig

        tp2_tokens, input_ids = tp2_generate_dump

        engine = Engine(
            qwen1_model,
            scheduler_config=SchedulerConfig(max_num_seqs=4, max_model_len=2048),
            device="cuda",
            model_config=qwen1_model.config,
        )
        request = GenerationRequest(
            prompt="",
            prompt_token_ids=input_ids.cuda(),
            max_tokens=len(tp2_tokens),
            temperature=0.0,
        )
        sequence = engine.generate(request)

        tp1_tokens = sequence.generated_token_ids
        assert tp1_tokens == tp2_tokens.tolist(), (
            f"greedy 生成结果不一致：\n  TP=1: {tp1_tokens}\n  TP=2: {tp2_tokens.tolist()}"
        )
