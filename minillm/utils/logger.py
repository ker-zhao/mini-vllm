import logging
import sys

DEFAULT_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
DEFAULT_DATEFMT = "%Y-%m-%d %H:%M:%S"


def configure_logging(level: int = logging.INFO) -> None:
    """
    配置 root logger，让 :func:`logging.getLogger` 风格的模块日志可见。

    ``minillm`` 里的模块有两类日志来源：引擎/调度器/服务层用
    ``logging.getLogger(__name__)``，它们只能经 root handler 输出；
    :func:`init_logger` 那批自带 handler。因此**每个进程入口都必须调用本函数**，
    否则前一类模块的 INFO 会被静默丢弃（``python -m minillm.server`` 曾如此）。

    幂等：``basicConfig`` 在 root 已有 handler 时不做任何事。刻意不加 ``force=True``，
    否则会摘掉 pytest 等外部框架挂在 root 上的捕获 handler。
    """
    logging.basicConfig(
        level=level,
        format=DEFAULT_FORMAT,
        datefmt=DEFAULT_DATEFMT,
    )


def init_logger(name: str = "mini_inference_engine") -> logging.Logger:
    """初始化logger

    自带一个 stdout handler，并**关闭向 root 传播**：否则在同时配置了 root 的入口
    （CLI / 服务器）下，同一条日志会被自己的 handler 与 root 的 handler 各打印一次。
    代价是这类日志不再进入 pytest 的 caplog 捕获（当前没有测试依赖它）。
    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        logger.setLevel(logging.INFO)

        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(logging.INFO)

        formatter = logging.Formatter(DEFAULT_FORMAT, datefmt=DEFAULT_DATEFMT)
        handler.setFormatter(formatter)

        logger.addHandler(handler)

    # 放在 if 之外：重复调用时 handlers 已存在，仍要保证传播被关掉
    logger.propagate = False

    return logger
