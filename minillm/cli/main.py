"""Main CLI entry point for miniLLM."""

import argparse
import logging
import sys
from collections.abc import Sequence

from minillm.cli.serve import serve_command
from minillm.utils.logger import configure_logging


def setup_logging(verbose: bool = False):
    """配置日志（委托给 :func:`minillm.utils.logger.configure_logging`）"""
    configure_logging(logging.DEBUG if verbose else logging.INFO)


def extract_subcommand_argv(argv: Sequence[str], command: str) -> list[str]:
    """
    取出子命令之后的原始参数，供 torchrun 自举原样转发。

    不能按固定下标切：``minillm -v serve ...`` 时子命令并不在 ``argv[1]``，
    会把 ``serve`` 本身也切进来，子进程再补一个 ``serve`` 就成了
    ``serve serve --model ...``，argparse 直接报 unrecognized。

    Args:
        argv: 不含程序名的完整参数（``sys.argv[1:]``）
        command: 子命令名

    Returns:
        子命令之后的参数；找不到子命令时返回空列表
    """
    try:
        return list(argv[argv.index(command) + 1 :])
    except ValueError:
        return []


def build_parser() -> argparse.ArgumentParser:
    """构造命令行解析器（单独抽出来便于测试直接断言子进程 argv）"""
    parser = argparse.ArgumentParser(
        prog="minillm",
        description="miniLLM - 高性能推理引擎",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="启用详细日志",
    )

    # 子命令
    subparsers = parser.add_subparsers(dest="command", help="可用命令")

    # serve 命令
    serve_parser = subparsers.add_parser("serve", help="启动 HTTP 推理服务")
    serve_parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="模型路径 (本地路径或 HuggingFace model ID)",
    )
    serve_parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="服务器主机地址 (默认: 0.0.0.0)",
    )
    serve_parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="服务器端口 (默认: 8000)",
    )
    serve_parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="运行设备，支持 cuda / cuda:N / cpu (默认: cuda)",
    )
    serve_parser.add_argument(
        "--max-concurrent",
        type=int,
        default=8,
        help="最大并发请求数 (默认: 8)",
    )
    serve_parser.add_argument(
        "--max-model-len",
        type=int,
        default=2048,
        help="最大模型长度 (默认: 2048)",
    )
    serve_parser.add_argument(
        "--max-batch-tokens",
        type=int,
        default=2048,
        help="最大批次 token 数 (默认: 2048)",
    )
    serve_parser.add_argument(
        "--scheduling-policy",
        type=str,
        default="fcfs",
        choices=["fcfs", "priority"],
        help="调度策略 (默认: fcfs)",
    )
    serve_parser.add_argument(
        "--disable-cors",
        action="store_true",
        help="禁用 CORS",
    )
    serve_parser.add_argument(
        "--reload",
        action="store_true",
        help="启用自动重载 (开发模式，与 --tp-size > 1 不兼容)",
    )
    serve_parser.add_argument(
        "--tensor-parallel-size",
        "--tp-size",
        dest="tp_size",
        type=int,
        default=1,
        help="张量并行度 (默认: 1，即关闭)。>1 时会自动以 torchrun 拉起 N 个进程",
    )
    serve_parser.add_argument(
        "--tp-backend",
        type=str,
        default="auto",
        choices=["auto", "nccl", "gloo"],
        help="张量并行的集合通信后端 (默认: auto，按可见 GPU 数选择)",
    )

    return parser


def main():
    """CLI 主入口"""
    parser = build_parser()

    # 解析参数
    args = parser.parse_args()

    # 设置日志
    setup_logging(args.verbose)

    # 执行命令
    if args.command == "serve":
        # 把 serve 之后的原始参数原样传给子进程（自举成 torchrun 时要用）
        serve_argv = extract_subcommand_argv(sys.argv[1:], args.command)
        serve_command(args, serve_argv)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
