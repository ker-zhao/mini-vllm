"""把 `minillm serve --tp-size N` 自举成 torchrun 多进程。

用户不需要记住 torchrun 的调用方式：

    minillm serve --model /path/to/model --tp-size 2

在检测到当前不在 torchrun 环境下时，本模块会用 ``torch.distributed.run``
把命令重新拉起 N 个进程。已经处于 torchrun 下时（``WORLD_SIZE`` 已设置）直接
返回 None，由当前进程继续，避免无限递归自举。
"""

import os
import subprocess
import sys
from collections.abc import Sequence

from minillm.utils.logger import init_logger

logger = init_logger(__name__)

# 多进程各自开满线程会互相争抢，反而拖慢整体
_CHILD_ENV_DEFAULTS = {"OMP_NUM_THREADS": "1"}


def in_torchrun() -> bool:
    """当前进程是否已经由 torchrun 拉起"""
    return "WORLD_SIZE" in os.environ and "RANK" in os.environ


def build_torchrun_command(tp_size: int, serve_argv: Sequence[str]) -> list[str]:
    """
    构造 torchrun 启动命令。

    Args:
        tp_size: 张量并行度，即每节点进程数
        serve_argv: `serve` 子命令之后的原始参数（不含 ``serve`` 本身）

    Returns:
        可直接交给 subprocess 的命令列表
    """
    return [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        f"--nproc-per-node={tp_size}",
        "-m",
        "minillm.cli.main",
        "serve",
        *serve_argv,
    ]


def maybe_reexec_as_torchrun(tp_size: int, backend: str, serve_argv: Sequence[str]) -> int | None:
    """
    必要时以 torchrun 重新拉起自己。

    Args:
        tp_size: 张量并行度
        backend: 传给子进程的 ``MINILLM_TP_BACKEND``
        serve_argv: `serve` 子命令之后的原始参数

    Returns:
        若发生了自举，返回子进程的退出码；否则返回 None 表示当前进程继续执行
    """
    if tp_size <= 1 or in_torchrun():
        return None

    cmd = build_torchrun_command(tp_size, serve_argv)
    env = os.environ.copy()
    env.update(_CHILD_ENV_DEFAULTS)
    env["MINILLM_TP_BACKEND"] = backend

    logger.info("以 torchrun 自举 %d 个进程: %s", tp_size, " ".join(cmd))

    # 交给 subprocess 而不是 execvp：torchrun 会负责信号转发，
    # 并在任一 worker 异常退出时清理其余 worker，比进程替换更可控。
    try:
        completed = subprocess.run(cmd, env=env)
    except FileNotFoundError:
        raise RuntimeError(
            f"无法启动 torchrun（{sys.executable} -m torch.distributed.run）。"
            "请确认 torch 安装完整，或直接使用 "
            f"`torchrun --nproc_per_node={tp_size} -m minillm.cli.main serve ...`"
        ) from None

    return completed.returncode
