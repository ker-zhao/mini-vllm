"""Serve command implementation."""

import logging
import signal
import sys
from collections.abc import Sequence

logger = logging.getLogger(__name__)


def install_follower_signal_handlers() -> None:
    """
    非 driver rank 的信号处理。

    非 driver 不跑 uvicorn，也就没有人安装信号处理器，默认行为是收到
    SIGINT/SIGTERM 时**立刻终止进程**。但此时它的 worker 线程正停在集合通信上，
    进程被直接杀掉会让 driver 的 broadcast 以 "pair closure" 失败。

    所以：第一次收到信号只记日志、继续等待 driver 广播退出指令；再收到一次才
    强制退出（给 driver 已经挂掉、等不到广播的情况留一个逃生口）。
    """
    state = {"count": 0}

    def _handle(signum: int, _frame) -> None:
        state["count"] += 1
        if state["count"] == 1:
            logger.info(
                "收到信号 %s：非 driver rank 继续等待 driver 广播退出指令"
                "（再收到一次信号将强制退出）",
                signum,
            )
            return
        logger.warning("再次收到信号 %s，非 driver rank 强制退出", signum)
        raise SystemExit(0)

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _handle)


def serve_command(args, serve_argv: Sequence[str] | None = None):
    """
    启动 HTTP 推理服务

    张量并行下只有 rank 0 提供 HTTP 服务；其它 rank 跑同样的模型与引擎初始化，
    然后留在后台线程里参与集合通信，直到 driver 广播出退出指令。

    Args:
        args: 命令行参数
        serve_argv: serve 子命令之后的原始参数（自举成 torchrun 时原样转发）
    """
    tp_size = getattr(args, "tp_size", 1)
    tp_backend = getattr(args, "tp_backend", "auto")

    if args.reload and tp_size > 1:
        logger.error("--reload 与 --tp-size > 1 不兼容：重载会重建 process group")
        sys.exit(2)

    # 不在 torchrun 环境下时，用 torchrun 把自己重新拉起 N 个进程
    from minillm.distributed.bootstrap import maybe_reexec_as_torchrun

    reexec_code = maybe_reexec_as_torchrun(tp_size, tp_backend, list(serve_argv or []))
    if reexec_code is not None:
        sys.exit(reexec_code)

    try:
        # 导入依赖
        import uvicorn

        from minillm.distributed.context import destroy_distributed
        from minillm.distributed.switch import is_driver
        from minillm.server import create_app
        from minillm.server.dependencies import app_state

        logger.info("=" * 60)
        logger.info("miniLLM Inference Server")
        logger.info("=" * 60)
        logger.info(f"Model: {args.model}")
        logger.info(f"Device: {args.device}")
        logger.info(f"Host: {args.host}")
        logger.info(f"Port: {args.port}")
        logger.info(f"Max concurrent: {args.max_concurrent}")
        logger.info(f"Max model length: {args.max_model_len}")
        logger.info(f"Scheduling policy: {args.scheduling_policy}")
        logger.info(f"Tensor parallel size: {tp_size}")
        if tp_size > 1:
            logger.info(f"Tensor parallel backend: {tp_backend}")
        logger.info("=" * 60)

        # 创建应用（张量并行下会在此初始化 process group）
        app = create_app(
            model_path=args.model,
            device=args.device,
            max_concurrent=args.max_concurrent,
            max_model_len=args.max_model_len,
            max_num_batched_tokens=args.max_batch_tokens,
            scheduling_policy=args.scheduling_policy,
            enable_cors=not args.disable_cors,
            tensor_parallel_size=tp_size,
            tp_backend=tp_backend,
        )

        try:
            if is_driver():
                logger.info("\n✓ Server is ready!")
                logger.info(f"   API endpoint: http://{args.host}:{args.port}")
                logger.info(f"   Documentation: http://{args.host}:{args.port}/docs")
                logger.info(f"   Health check: http://{args.host}:{args.port}/health")
                logger.info("\nPress Ctrl+C to stop the server\n")

                # 启动服务器（reload 需要 fork 子进程，与 process group 冲突，
                # 上面已保证 tp_size > 1 时不会走到这里）
                uvicorn.run(
                    app,
                    host=args.host,
                    port=args.port,
                    log_level="info",
                    reload=args.reload,
                )
            else:
                # 非 driver：不提供 HTTP，只留在后台线程里参与集合通信，
                # 直到 driver 广播出 Shutdown（worker 线程退出后本调用返回）
                install_follower_signal_handlers()
                logger.info("\n非 driver rank：等待 driver 广播退出指令\n")
                inference_service = app_state.inference_service
                if inference_service is None:
                    raise RuntimeError("inference service 未初始化")
                inference_service.wait_until_shutdown()
        finally:
            # 所有 rank 都会走到这里，且此时 worker 线程均已退出，
            # 销毁 process group 是安全的
            destroy_distributed()

    except ImportError as e:
        logger.error(f"Missing dependency: {e}")
        logger.error("Please install server dependencies:")
        logger.error("  pip install 'minillm[server]'")
        sys.exit(1)
    except KeyboardInterrupt:
        logger.info("\nServer stopped by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Failed to start server: {e}", exc_info=True)
        sys.exit(1)
