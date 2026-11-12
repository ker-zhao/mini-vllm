"""Server entry point for IDE debugging.

Configured via environment variables instead of CLI arguments.
Uses the same server startup code as the CLI entry point.

Environment variables (via .env.local file):
    MINIVLLM_MODEL_PATH - 模型路径（必填）
    MINIVLLM_HOST - 服务地址（默认 0.0.0.0）
    MINIVLLM_PORT - 端口（默认 8000）
    MINIVLLM_DEVICE - 设备，支持 cuda / cuda:N / cpu（默认 cuda）
    MINIVLLM_MAX_CONCURRENT - 最大并发请求数（默认 8）
    MINIVLLM_MAX_MODEL_LEN - 最大模型长度（默认 2048）
    MINIVLLM_MAX_BATCH_TOKENS - 最大批次 token 数（默认 2048）
    MINIVLLM_SCHEDULING_POLICY - 调度策略 fcfs / priority（默认 fcfs）
    MINIVLLM_DISABLE_CORS - 置 1 关闭 CORS（默认 0）
    MINIVLLM_TP_SIZE - 张量并行度（默认 1，即关闭）
    MINIVLLM_TP_BACKEND - 张量并行后端 auto / nccl / gloo（默认 auto）

另有与入口无关的调优变量：``MINIVLLM_TP_TIMEOUT_S``（集合通信看门狗超时，默认 180 秒）、
``MINIVLLM_USE_TRITON_OPS``（Triton 算子开关，留空默认启用）。

Usage:
    python -m minivllm.server
    or run/debug this module directly in your IDE

.env.local 由 IDE 的 envFile 机制注入；终端里直接运行需
``set -a; source .env.local; set +a``（本仓库不依赖 python-dotenv）。

张量并行说明：``MINIVLLM_TP_SIZE > 1`` 时会自动以 torchrun 拉起 N 个进程，
此时 IDE 的断点只会命中最先启动的那个进程（它同时也是 driver）。
调试多 rank 行为建议直接用 ``mini-vllm serve --tp-size N`` 观察日志。
"""

from minivllm.launcher import main_from_env

if __name__ == "__main__":
    main_from_env()
