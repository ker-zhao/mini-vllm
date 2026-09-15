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

Usage:
    python -m minillm.server
    or run/debug this module directly in your IDE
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

    print("\n" + "=" * 60)
    print("miniLLM 服务器 - IDE 调试模式")
    print("=" * 60)
    print(f"模型路径: {model_path}")
    print(f"服务地址: http://{host}:{port}")
    print(f"设备: {device}")
    print(f"最大并发: {max_concurrent}")
    print(f"最大长度: {max_model_len}")
    print("=" * 60 + "\n")

    # 导入并调用服务器启动函数（与 CLI 相同的代码路径）
    import uvicorn

    from minillm.server.app import create_app

    # 创建 FastAPI 应用
    app = create_app(
        model_path=model_path,
        device=device,
        max_concurrent=max_concurrent,
        max_model_len=max_model_len,
    )

    # 启动服务器
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
