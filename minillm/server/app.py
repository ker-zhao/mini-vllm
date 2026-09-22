"""FastAPI application for miniLLM inference server."""

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from minillm.distributed.context import init_distributed
from minillm.server.dependencies import app_state
from minillm.server.routes import router
from minillm.service import InferenceService, ModelManager

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    logger.info("Starting miniLLM server...")
    yield
    logger.info("Shutting down miniLLM server...")

    # 先让后台工作线程退出（张量并行下 worker 会把 Shutdown 广播给所有 rank，
    # 保证各 rank 在同一轮离开生成循环），之后再释放模型。
    # process group 的销毁不在这里做：非 driver rank 不经过 lifespan，
    # 由 minillm.launcher.run_server 在所有 rank 上都走到的 finally 里统一销毁。
    if app_state.inference_service is not None:
        logger.info("Shutting down inference service...")
        app_state.inference_service.shutdown()

    # 清理资源
    if app_state.model_manager is not None:
        logger.info("Unloading model...")
        app_state.model_manager.unload()


def create_app(
    model_path: str,
    device: str = "cuda",
    max_concurrent: int = 8,
    max_model_len: int = 2048,
    max_num_batched_tokens: int = 2048,
    scheduling_policy: str = "fcfs",
    enable_cors: bool = True,
    tensor_parallel_size: int = 1,
    tp_backend: str = "auto",
) -> FastAPI:
    """
    创建 FastAPI 应用

    张量并行需要 torchrun 环境：``tensor_parallel_size > 1`` 时会在加载模型
    之前初始化 process group，并把 device 解析成带序号的 ``cuda:N``。
    关闭时（默认）本函数的行为与之前完全一致。

    Args:
        model_path: 模型路径
        device: 设备
        max_concurrent: 最大并发数
        max_model_len: 最大模型长度
        max_num_batched_tokens: 最大批次 token 数
        scheduling_policy: 调度策略
        enable_cors: 是否启用 CORS
        tensor_parallel_size: 张量并行度（1 表示关闭）
        tp_backend: 集合通信后端（auto/nccl/gloo）

    Returns:
        FastAPI 应用实例
    """
    # 必须在模型加载之前完成：各切分层在构造时就要知道自己的 rank 与 world_size
    tp_ctx = init_distributed(tp_size=tensor_parallel_size, backend=tp_backend, device=device)
    if tp_ctx is not None:
        # 具体到 cuda:N，否则 KV cache 会落到 device 0 上
        device = tp_ctx.device

    # 创建应用
    app = FastAPI(
        title="miniLLM Inference Server",
        description="OpenAI-compatible inference server for miniLLM",
        version="0.1.0",
        lifespan=lifespan,
    )

    # CORS 中间件
    if enable_cors:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    # 请求日志中间件
    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        start_time = time.time()
        response = await call_next(request)
        duration = time.time() - start_time

        logger.info(
            f"{request.method} {request.url.path} - "
            f"Status: {response.status_code} - "
            f"Duration: {duration:.3f}s"
        )
        return response

    # 全局异常处理
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.error(f"Unhandled exception: {exc}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "message": str(exc),
                    "type": "internal_server_error",
                    "code": "internal_error",
                }
            },
        )

    # 注册路由
    app.include_router(router)

    # 初始化模型和服务
    logger.info("Initializing model manager...")
    app_state.model_manager = ModelManager(
        model_path=model_path,
        device=device,
        tp_rank=tp_ctx.rank if tp_ctx is not None else 0,
        tp_size=tp_ctx.world_size if tp_ctx is not None else 1,
    )

    logger.info("Loading model...")
    model, tokenizer = app_state.model_manager.load()

    logger.info("Initializing inference service...")
    app_state.inference_service = InferenceService(
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_concurrent=max_concurrent,
        max_model_len=max_model_len,
        max_num_batched_tokens=max_num_batched_tokens,
        scheduling_policy=scheduling_policy,
    )

    logger.info("✓ Server initialization complete")

    return app
