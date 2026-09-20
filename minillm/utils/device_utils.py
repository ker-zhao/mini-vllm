"""设备字符串解析工具。

引擎内部设备一直以裸字符串传递（如 ``"cuda"`` / ``"cpu"``）。启用张量并行后
需要落到具体的 ``cuda:N``，本模块负责把用户输入与 local_rank 合成为最终设备串。
"""

import torch

__all__ = ["resolve_device", "is_cuda_device"]


def resolve_device(arg: str, local_rank: int = 0) -> str:
    """
    把 ``--device`` 的取值解析成带序号的设备串。

    规则：
    - ``cuda``   → ``cuda:{local_rank}``：多卡时"每进程一张卡"的标准行为
    - ``cuda:N`` → ``cuda:N``：**绝对**设备，所有 rank 都用它。
      这是单卡上模拟张量并行的入口（NCCL 会拒绝两个 rank 同卡，
      需配合 ``--tp-backend gloo``）
    - ``cpu``    → ``cpu``：所有 rank 共用 CPU

    Args:
        arg: 用户传入的设备字符串
        local_rank: 本进程在节点内的序号（张量并行时由 torchrun 提供）

    Returns:
        最终设备字符串

    Raises:
        ValueError: 设备字符串无法识别
    """
    if arg == "cpu":
        return "cpu"

    if arg == "cuda":
        return f"cuda:{local_rank}"

    if arg.startswith("cuda:"):
        suffix = arg[len("cuda:") :]
        if not suffix.isdigit():
            raise ValueError(f"无法识别的设备: {arg!r}，cuda 序号必须是整数")
        return arg

    raise ValueError(f"无法识别的设备: {arg!r}，可选 'cpu' / 'cuda' / 'cuda:N'")


def is_cuda_device(device: str) -> bool:
    """设备是否落在 CUDA 上（供需要区分 CPU/CUDA 的分支使用）"""
    return device.startswith("cuda") and torch.cuda.is_available()
