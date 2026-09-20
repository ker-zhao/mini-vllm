"""张量并行的进程组初始化与销毁。

进程模型：**torchrun 多进程、每进程一张卡、NCCL 通信**。本模块负责读取
torchrun 注入的环境变量、选定通信后端、初始化 process group，并把结果登记到
:mod:`minillm.distributed.switch` 的全局上下文里。

单卡模拟说明
------------
NCCL 运行时会拒绝两个 rank 落在同一张卡上（``Duplicate GPU detected``），
所以单卡上无法用 NCCL 跑 ``tp_size > 1``。``backend="auto"`` 会在
``torch.cuda.device_count() < world_size`` 时退化为 gloo，从而支持在单卡上
以多进程方式验证张量并行的**控制流与数值正确性**（注意：gloo 路径跑通不代表
NCCL 路径已被验证）。
"""

import os
from dataclasses import dataclass
from datetime import timedelta

import torch
import torch.distributed as dist

from minillm.distributed.switch import get_tp_context, set_tp_context, use_tp
from minillm.utils.device_utils import resolve_device
from minillm.utils.logger import init_logger

logger = init_logger(__name__)

# 任何一次集合通信无进展时的看门狗超时。模型加载期间没有集合通信，
# 因此各 rank 加载耗时不同不会误触发。
TIMEOUT_ENV_VAR = "MINILLM_TP_TIMEOUT_S"
DEFAULT_TIMEOUT_S = 180

_KNOWN_BACKENDS = ("auto", "nccl", "gloo")


@dataclass(frozen=True)
class TPContext:
    """张量并行的全局上下文"""

    rank: int
    local_rank: int
    world_size: int
    backend: str
    device: str

    def describe(self) -> str:
        return f"TP: rank={self.rank}/{self.world_size} backend={self.backend} device={self.device}"


def _resolve_timeout(env_var: str, default: int) -> timedelta:
    raw = os.environ.get(env_var, "").strip()
    if not raw:
        return timedelta(seconds=default)
    try:
        return timedelta(seconds=int(raw))
    except ValueError as exc:
        raise ValueError(f"{env_var} 必须是整数秒，当前为 {raw!r}") from exc


def resolve_backend(backend: str, world_size: int) -> str:
    """
    把 ``--tp-backend`` 的取值解析成实际使用的 torch.distributed 后端。

    ``auto`` 在可见 GPU 数不足以覆盖 world_size 时退化为 gloo（单卡模拟场景）。
    """
    if backend not in _KNOWN_BACKENDS:
        raise ValueError(f"未知的 tp backend: {backend!r}，可选 {list(_KNOWN_BACKENDS)}")

    if backend != "auto":
        return backend

    device_count = torch.cuda.device_count()
    if device_count >= world_size:
        return "nccl"

    logger.warning(
        "auto backend selected gloo (cuda device_count=%d < world_size=%d)，"
        "这是单卡模拟，NCCL 路径未经验证",
        device_count,
        world_size,
    )
    return "gloo"


def init_distributed(
    tp_size: int,
    backend: str = "auto",
    device: str = "cuda",
    timeout_s: int | None = None,
) -> TPContext | None:
    """
    初始化张量并行的 process group。

    必须在**主线程**调用，且应在模型加载之前完成。

    Args:
        tp_size: 张量并行度；``<= 1`` 时直接返回 None（单卡路径）
        backend: ``auto`` / ``nccl`` / ``gloo``
        device: 用户传入的 ``--device`` 原始值，内部会按 local_rank 解析成具体设备
        timeout_s: 集合通信看门狗超时（秒）；None 时读环境变量

    Returns:
        TPContext；未启用张量并行时返回 None

    Raises:
        RuntimeError: 声明了 tp_size > 1 但不在 torchrun 环境下启动
    """
    if tp_size <= 1:
        set_tp_context(None)
        return None

    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        raise RuntimeError(
            f"tp_size={tp_size} 需要在 torchrun 下启动。"
            "请用 `minillm serve --tp-size N ...`（会自动自举），"
            "或 `torchrun --nproc_per_node=N -m minillm.cli.main serve ...`"
        )

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    world_size = int(os.environ["WORLD_SIZE"])

    if world_size != tp_size:
        raise RuntimeError(f"torchrun 提供的 world_size={world_size} 与 --tp-size={tp_size} 不一致")

    resolved_device = resolve_device(device, local_rank)

    # set_device 只作用于调用线程。模型加载在主线程做（用显式 device 串），
    # 但前向跑在 AsyncEngine 的后台线程里，那里需要再设一次。
    # 用解析后的设备而非 local_rank：显式 cuda:N 时所有 rank 都落在同一张卡上。
    if resolved_device.startswith("cuda"):
        torch.cuda.set_device(resolved_device)

    resolved_backend = resolve_backend(backend, world_size)

    timeout = (
        timedelta(seconds=timeout_s)
        if timeout_s is not None
        else _resolve_timeout(TIMEOUT_ENV_VAR, DEFAULT_TIMEOUT_S)
    )

    dist.init_process_group(
        backend=resolved_backend,
        rank=rank,
        world_size=world_size,
        timeout=timeout,
    )

    ctx = TPContext(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        backend=resolved_backend,
        device=resolved_device,
    )
    set_tp_context(ctx)

    logger.info(ctx.describe())
    return ctx


def destroy_distributed() -> None:
    """
    销毁 process group。

    **只能由主线程在显式 shutdown 路径上调用**，且必须在所有 rank 都已离开
    集合通信之后（即所有 AsyncEngine worker 线程都已 join）。不要放到
    ``__del__`` 里——解释器退出时可能从任意线程触发。
    """
    if not use_tp():
        set_tp_context(None)
        return

    _best_effort_barrier()

    try:
        dist.destroy_process_group()
    except Exception as exc:  # pragma: no cover - 退出路径的兜底
        logger.warning("销毁 process group 失败（忽略）: %s", exc)

    set_tp_context(None)


def _best_effort_barrier(timeout_s: float = 30.0) -> None:
    """
    退出前的尽力同步；失败只记 debug 日志，不阻塞退出。

    各 rank 退出本来就有先后：driver 的 worker 先广播出 Shutdown 再退出，
    follower 收到后才退出，所以 driver 的主线程可能已经销毁进程组而 follower
    才走到这里。这种失败在退出路径上没有危害（每个 rank 的 worker 都已 join），
    刻意记为 debug 以免刷出误导性的告警。
    """
    if not dist.is_initialized():
        return

    try:
        if dist.get_backend() == "gloo":
            # gloo 支持 monitored_barrier，超时可控（NCCL 不支持该接口）
            dist.monitored_barrier(timeout=timedelta(seconds=timeout_s))
        else:
            dist.barrier()
    except Exception as exc:
        logger.debug("退出前 barrier 未完成（各 rank 退出有先后，正常）: %s", exc)


def describe_current() -> str:
    """当前上下文的可读描述（供日志使用）"""
    ctx = get_tp_context()
    if ctx is None:
        return "TP: disabled (tp_size=1)"
    return ctx.describe()
