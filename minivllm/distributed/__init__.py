"""张量并行（Tensor Parallelism）支持。

模块分工：
- :mod:`~minivllm.distributed.switch` —— 叶子模块，只持有全局上下文与
  ``use_tp()`` 判断，供任何代码安全导入而不产生循环依赖
- :mod:`~minivllm.distributed.context` —— process group 的初始化与销毁
- :mod:`~minivllm.distributed.comm` —— 集合通信封装（关闭时全部退化为 no-op）
- :mod:`~minivllm.distributed.commands` —— driver 广播给其它 rank 的指令
- :mod:`~minivllm.distributed.bootstrap` —— `--tp-size N` 自举成 torchrun
- :mod:`~minivllm.distributed.tp_layers` —— 行/列并行的切分层
"""

from minivllm.distributed.comm import (
    all_gather_last_dim,
    all_reduce,
    barrier,
    broadcast_object,
    broadcast_tensor,
)
from minivllm.distributed.commands import (
    AbortRequestCommand,
    AddRequestCommand,
    Command,
    ShutdownCommand,
    command_from_payload,
)
from minivllm.distributed.context import (
    TPContext,
    describe_current,
    destroy_distributed,
    init_distributed,
    resolve_backend,
)
from minivllm.distributed.switch import (
    get_tp_context,
    is_driver,
    set_tp_context,
    tp_rank,
    tp_size,
    use_tp,
)

__all__ = [
    "AbortRequestCommand",
    "AddRequestCommand",
    "Command",
    "ShutdownCommand",
    "TPContext",
    "all_gather_last_dim",
    "all_reduce",
    "barrier",
    "broadcast_object",
    "broadcast_tensor",
    "command_from_payload",
    "describe_current",
    "destroy_distributed",
    "get_tp_context",
    "init_distributed",
    "is_driver",
    "resolve_backend",
    "set_tp_context",
    "tp_rank",
    "tp_size",
    "use_tp",
]
