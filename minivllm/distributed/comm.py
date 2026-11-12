"""张量并行的集合通信封装。

这一层是模型与引擎唯一的通信入口。**每个函数在张量并行关闭时都退化为
no-op / 恒等返回**，这正是 ``tp_size == 1`` 能做到零回归的关键：

    def all_reduce(tensor):
        if not use_tp():
            return tensor      # 单卡路径：什么都不做

单卡模拟的 gloo 逃生路径
------------------------
gloo 默认只面向 CPU 张量。实测它在 CUDA fp16 张量上也能工作，但这属于非官方
支持；设置 ``MINIVLLM_TP_GLOO_CPU_STAGING=1`` 可在出问题时强制把张量搬回 CPU
做通信再搬回来，用于定位问题。
"""

import os
import threading
from datetime import timedelta
from typing import Any, cast

import torch
import torch.distributed as dist

from minivllm.distributed.switch import get_tp_context, use_tp

CPU_STAGING_ENV_VAR = "MINIVLLM_TP_GLOO_CPU_STAGING"

# 允许发起集合通信的线程（见 register_collective_thread）
_collective_thread_ident: int | None = None


def register_collective_thread(ident: int | None) -> None:
    """
    登记"唯一允许发起集合通信的线程"（传 None 取消登记）。

    张量并行的正确性依赖所有 rank 在**固定位置**严格 lockstep 地调用同一批
    集合通信。若某个 HTTP 线程也去跑模型前向，就会发起没人匹配的通信，让所有
    rank 一起挂死到超时——实测就是这么挂的（/health 卡满 180s 后 gloo pair
    被关闭）。登记之后，从其它线程发起的集合通信会立刻报错，而不是静默挂死。

    未登记时不做任何检查，因此不接管线程模型的调用方（如测试脚本）不受影响。
    """
    global _collective_thread_ident
    _collective_thread_ident = ident


def _check_collective_thread(operation: str) -> None:
    if _collective_thread_ident is None or threading.get_ident() == _collective_thread_ident:
        return

    raise RuntimeError(
        f"集合通信 {operation} 只能由张量并行的 worker 线程发起，"
        "当前调用来自其它线程。模型前向必须在 AsyncEngine 的 worker 线程里执行，"
        "否则各 rank 会失去 lockstep 并一起挂死到超时。"
    )


# torch 2.13 把 all_gather_into_tensor 更名为 all_gather_single，这里做跨版本兼容
_all_gather_into: Any = getattr(dist, "all_gather_single", None)
if _all_gather_into is None:  # pragma: no cover - 旧版 torch 分支
    _all_gather_into = cast(Any, dist.all_gather_into_tensor)


def _current_device() -> torch.device | None:
    ctx = get_tp_context()
    if ctx is None or not ctx.device.startswith("cuda"):
        return None
    return torch.device(ctx.device)


def _use_cpu_staging(tensor: torch.Tensor) -> bool:
    """是否需要把张量搬到 CPU 再做通信（仅 gloo + CUDA 张量 + 显式开启时）"""
    if not tensor.is_cuda:
        return False
    ctx = get_tp_context()
    if ctx is None or ctx.backend != "gloo":
        return False
    return os.environ.get(CPU_STAGING_ENV_VAR, "").strip() == "1"


def all_reduce(tensor: torch.Tensor, op: dist.ReduceOp.RedOpType = dist.ReduceOp.SUM):
    """
    所有 rank 求和（原地）。

    用于行并行层的输出：各 rank 算的是部分和，求和后才等价于完整权重的结果。
    返回值与入参是同一个张量（原地修改），调用方可直接 `x = all_reduce(x)`。
    """
    if not use_tp():
        return tensor

    _check_collective_thread("all_reduce")

    if _use_cpu_staging(tensor):
        staged = tensor.detach().cpu()
        dist.all_reduce(staged, op=op)
        tensor.copy_(staged.to(tensor.device))
        return tensor

    dist.all_reduce(tensor, op=op)
    return tensor


def all_gather_last_dim(tensor: torch.Tensor) -> torch.Tensor:
    """
    沿最后一维 all-gather，**所有 rank 都拿到拼接后的完整张量**。

    用于把按 vocab 切分的 logits 拼回全量：``[num_reqs, vocab/tp]``
    → ``[num_reqs, vocab]``。
    """
    if not use_tp():
        return tensor

    _check_collective_thread("all_gather_last_dim")

    if tensor.ndim == 0:
        raise ValueError("all_gather_last_dim 不支持 0 维张量")

    # all_gather_into_tensor 只能在第 0 维拼接，先把待拼维度转到最前
    gathered = _all_gather_first_dim(tensor.transpose(0, -1).contiguous())
    return gathered.transpose(0, -1)


def _all_gather_first_dim(tensor: torch.Tensor) -> torch.Tensor:
    """沿第 0 维 all-gather。要求 tensor 已 contiguous。"""
    ctx = get_tp_context()
    if ctx is None:
        return tensor

    out_shape = (tensor.shape[0] * ctx.world_size, *tensor.shape[1:])

    if _use_cpu_staging(tensor):
        staged = tensor.detach().cpu()
        out = torch.empty(out_shape, dtype=staged.dtype)
        _all_gather_into(out, staged)
        return out.to(tensor.device)

    out = torch.empty(out_shape, dtype=tensor.dtype, device=tensor.device)
    _all_gather_into(out, tensor)
    return out


def broadcast_object(obj: Any, src: int = 0) -> Any:
    """
    广播一个任意 Python 对象（内部走 pickle），**所有 rank 都参与**。

    这是张量并行下每轮迭代的同步点：driver 把本轮指令与是否执行 step 广播出去，
    其它 rank 借此与 driver 保持完全一致。
    """
    if not use_tp():
        return obj

    _check_collective_thread("broadcast_object")

    payload = [obj]
    # NCCL 需要一个具体设备来承载序列化后的字节流；gloo 用 CPU
    device = _current_device()
    if device is not None:
        dist.broadcast_object_list(payload, src=src, device=device)
    else:
        dist.broadcast_object_list(payload, src=src)
    return payload[0]


def broadcast_tensor(tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
    """把 ``src`` rank 的张量广播给所有 rank（原地覆盖其它 rank 的值）"""
    if not use_tp():
        return tensor

    _check_collective_thread("broadcast_tensor")

    if _use_cpu_staging(tensor):
        staged = tensor.cpu()
        dist.broadcast(staged, src=src)
        tensor.copy_(staged.to(tensor.device))
        return tensor

    dist.broadcast(tensor, src=src)
    return tensor


def barrier(timeout_s: float = 30.0) -> bool:
    """
    尽力同步所有 rank；返回是否成功（失败不抛异常）。

    gloo 走 ``monitored_barrier`` 以支持超时；NCCL 不支持该接口，退回普通 barrier。
    """
    if not use_tp() or not dist.is_initialized():
        return True

    _check_collective_thread("barrier")

    try:
        if dist.get_backend() == "gloo":
            dist.monitored_barrier(timeout=timedelta(seconds=timeout_s))
        else:
            dist.barrier()
        return True
    except Exception:
        return False
