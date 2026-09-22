"""Serve command implementation."""

import argparse
from collections.abc import Sequence

from minillm.launcher import ServeConfig, run_server


def serve_command(args: argparse.Namespace, serve_argv: Sequence[str] | None = None) -> None:
    """
    启动 HTTP 推理服务（CLI 入口）。

    实际逻辑在 :func:`minillm.launcher.run_server`，与 env 入口
    （``python -m minillm.server``）共用；这里只负责把 argparse 结果转成配置，
    并声明「自举成 torchrun 时该怎么重启本入口」。

    Args:
        args: 命令行参数
        serve_argv: serve 子命令之后的原始参数（自举成 torchrun 时原样转发）
    """
    config = ServeConfig.from_cli_args(args)
    run_server(
        config,
        entry_module="minillm.cli.main",
        entry_args=["serve", *(serve_argv or [])],
    )
