"""张量并行测试的公共 fixture。

这些测试**不需要多进程**：切分逻辑只依赖 :func:`tp_rank` / :func:`tp_size`
读到的全局上下文。因此在单进程内伪造一个上下文即可逐 rank 验证切分结果。
"""

from collections.abc import Callable, Iterator

import pytest

from minivllm.distributed.context import TPContext
from minivllm.distributed.switch import set_tp_context


@pytest.fixture
def fake_tp() -> Iterator[Callable[[int, int], None]]:
    """
    返回一个 ``set(rank, world_size)`` 回调，用于伪造张量并行上下文。

    注意：伪造出的上下文会让 ``use_tp()`` 返回 True，此时**不能**调用任何
    集合通信（process group 并未初始化）。本目录的测试只验证切分与形状。
    """
    created: list[TPContext] = []

    def _set(rank: int, world_size: int) -> None:
        ctx = TPContext(
            rank=rank,
            local_rank=rank,
            world_size=world_size,
            backend="gloo",
            device="cpu",
        )
        created.append(ctx)
        set_tp_context(ctx)

    try:
        yield _set
    finally:
        set_tp_context(None)
