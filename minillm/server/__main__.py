"""Server entry point for IDE debugging.

Configured via environment variables instead of CLI arguments.
Uses the same server startup code as the CLI entry point.

Environment variables (via .env.local file):
    MINILLM_MODEL_PATH - Model path (required)
    MINILLM_HOST - Host address (default 0.0.0.0)
    MINILLM_PORT - Port number (default 8000)
    MINILLM_DEVICE - Device (default cuda)
    MINILLM_MAX_CONCURRENT - Max concurrent requests (default 4)
    MINILLM_MAX_MODEL_LEN - Max model length (default 2048)
    MINILLM_TP_SIZE - Tensor parallel size (default 1, i.e. disabled)
    MINILLM_TP_BACKEND - Tensor parallel backend (default auto)

Usage:
    python -m minillm.server
    or run/debug this module directly in your IDE

张量并行说明：``MINILLM_TP_SIZE > 1`` 时会自动以 torchrun 拉起 N 个进程，
此时 IDE 的断点只会命中最先启动的那个进程（它同时也是 driver）。
调试多 rank 行为建议直接用 ``minillm serve --tp-size N`` 观察日志。
"""

import os
import sys


def main():
    """从环境变量读取配置并启动服务器"""
    # 读取环境变量
    model_path = os.environ.get("MINILLM_MODEL_PATH")
    if not model_path:
        print("错误: 未设置 MINILLM_MODEL_PATH 环境变量", file=sys.stderr)
        print("请创建 .env.local 文件并配置模型路径", file=sys.stderr)
        sys.exit(1)

    host = os.environ.get("MINILLM_HOST", "0.0.0.0")
    port = int(os.environ.get("MINILLM_PORT", "8000"))
    device = os.environ.get("MINILLM_DEVICE", "cuda")
    max_concurrent = int(os.environ.get("MINILLM_MAX_CONCURRENT", "4"))
    max_model_len = int(os.environ.get("MINILLM_MAX_MODEL_LEN", "2048"))
    tp_size = int(os.environ.get("MINILLM_TP_SIZE", "1"))
    tp_backend = os.environ.get("MINILLM_TP_BACKEND", "auto")

    print("\n" + "=" * 60)
    print("miniLLM 服务器 - IDE 调试模式")
    print("=" * 60)
    print(f"模型路径: {model_path}")
    print(f"服务地址: http://{host}:{port}")
    print(f"设备: {device}")
    print(f"最大并发: {max_concurrent}")
    print(f"最大长度: {max_model_len}")
    print(f"张量并行度: {tp_size}")
    print("=" * 60 + "\n")

    # 不在 torchrun 环境下时，用 torchrun 重新拉起 N 个进程
    from minillm.distributed.bootstrap import maybe_reexec_as_torchrun
    from minillm.distributed.context import destroy_distributed
    from minillm.distributed.switch import is_driver

    reexec_code = maybe_reexec_as_torchrun(tp_size, tp_backend, [])
    if reexec_code is not None:
        sys.exit(reexec_code)

    # 导入并调用服务器启动函数（与 CLI 相同的代码路径）
    import uvicorn

    from minillm.server.app import create_app
    from minillm.server.dependencies import app_state

    # 创建 FastAPI 应用
    app = create_app(
        model_path=model_path,
        device=device,
        max_concurrent=max_concurrent,
        max_model_len=max_model_len,
        tensor_parallel_size=tp_size,
        tp_backend=tp_backend,
    )

    try:
        if is_driver():
            uvicorn.run(app, host=host, port=port)
        else:
            # 非 driver 没有 uvicorn，需要自己接管信号，否则会被直接杀死
            from minillm.cli.serve import install_follower_signal_handlers

            install_follower_signal_handlers()
            print("非 driver rank：等待 driver 广播退出指令")
            inference_service = app_state.inference_service
            if inference_service is None:
                raise RuntimeError("inference service 未初始化")
            inference_service.wait_until_shutdown()
    finally:
        destroy_distributed()


if __name__ == "__main__":
    main()
