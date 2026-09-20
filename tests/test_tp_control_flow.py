"""张量并行的控制流测试。

在子进程里用 torchrun 拉起 2 个 rank，跑一个微型随机模型（不需要 checkpoint），
验证调度与控制流本身：请求广播、流式结束标记、abort 的跨 rank 传播、
以及停机时所有 rank 能在同一轮退出（不挂死在集合通信上）。

数值正确性由 ``tests/test_tp_equivalence.py`` 用真实模型覆盖。
"""

import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKER_SCRIPT = REPO_ROOT / "scripts" / "tp_control_flow_test.py"

# 控制流出错的典型症状是挂死而非报错，必须有超时兜底
SUBPROCESS_TIMEOUT_S = 300

pytestmark = [
    pytest.mark.slow,
    pytest.mark.integration,
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="PagedAttention 的 Triton 内核需要 CUDA"
    ),
]


def test_tensor_parallel_control_flow():
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        "--nproc-per-node=2",
        str(WORKER_SCRIPT),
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
            f"控制流测试超时（{SUBPROCESS_TIMEOUT_S}s），很可能挂死在集合通信上。\n"
            f"stdout:\n{exc.stdout}\nstderr:\n{exc.stderr}"
        )

    assert completed.returncode == 0, (
        f"控制流测试失败（exit={completed.returncode}）\n"
        f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )
    # 脚本内部会断言各 rank 的完成序列一致，并把结论打到 stdout
    assert "所有 2 个 rank 的完成序列完全一致" in completed.stdout, completed.stdout
