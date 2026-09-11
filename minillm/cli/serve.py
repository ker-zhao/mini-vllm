"""Serve command implementation."""

import logging
import sys

logger = logging.getLogger(__name__)


def serve_command(args):
    """
    启动 HTTP 推理服务

    Args:
        args: 命令行参数
    """
    try:
        # 导入依赖
        import uvicorn

        from minillm.server import create_app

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
        logger.info("=" * 60)

        # 创建应用
        app = create_app(
            model_path=args.model,
            device=args.device,
            max_concurrent=args.max_concurrent,
            max_model_len=args.max_model_len,
            max_num_batched_tokens=args.max_batch_tokens,
            scheduling_policy=args.scheduling_policy,
            enable_cors=not args.disable_cors,
        )

        logger.info("\n✓ Server is ready!")
        logger.info(f"   API endpoint: http://{args.host}:{args.port}")
        logger.info(f"   Documentation: http://{args.host}:{args.port}/docs")
        logger.info(f"   Health check: http://{args.host}:{args.port}/health")
        logger.info("\nPress Ctrl+C to stop the server\n")

        # 启动服务器
        uvicorn.run(
            app,
            host=args.host,
            port=args.port,
            log_level="info",
            reload=args.reload,
        )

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
