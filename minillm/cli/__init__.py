"""Command-line interface for miniLLM."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from minillm.cli.main import main as main

__all__ = ["main"]


def __getattr__(name: str) -> Any:
    """
    延迟导出 ``main``。

    置顶 ``from minillm.cli.main import main`` 会让包先导入一次
    ``minillm.cli.main``，于是 ``python -m minillm.cli.main``（torchrun 自举
    用的就是这种形式）每次都打印
    ``RuntimeWarning: 'minillm.cli.main' found in sys.modules ...``。
    """
    if name == "main":
        from minillm.cli.main import main

        return main
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
