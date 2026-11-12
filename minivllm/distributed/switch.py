"""张量并行的启用开关与全局上下文。

本模块是 ``minivllm.distributed`` 的叶子模块：**只依赖标准库与 torch**，
不导入包内其它模块，任何需要判断"当前是否在张量并行下"的代码都可以安全地
导入它而不产生循环依赖。这与 :mod:`minivllm.triton_ops.switch` 的约定一致。

张量并行关闭时（``tp_size == 1``），全流程行为与单卡完全一致。
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from minivllm.distributed.context import TPContext

_context: "TPContext | None" = None


def set_tp_context(ctx: "TPContext | None") -> None:
    """设置全局张量并行上下文（None 表示关闭）"""
    global _context
    _context = ctx


def get_tp_context() -> "TPContext | None":
    """获取全局张量并行上下文；未启用时为 None"""
    return _context


def use_tp() -> bool:
    """
    当前是否处于真正的张量并行下（world_size > 1）。

    所有张量并行专属逻辑都必须挂在这个判断之后，保证 ``tp_size == 1`` 时
    逐行等价于单卡路径。
    """
    return _context is not None and _context.world_size > 1


def is_driver() -> bool:
    """
    本进程是否为 driver（rank 0）。

    driver 负责接收 HTTP 请求、执行采样，并把指令/结果广播给其它 rank。
    张量并行关闭时恒为 True。
    """
    return _context is None or _context.rank == 0


def tp_rank() -> int:
    """本进程的 rank；未启用时恒为 0"""
    return 0 if _context is None else _context.rank


def tp_size() -> int:
    """张量并行度；未启用时恒为 1"""
    return 1 if _context is None else _context.world_size
