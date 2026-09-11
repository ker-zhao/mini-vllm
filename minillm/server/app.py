"""FastAPI application for miniLLM inference server."""

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from minillm.server.routes import router
from minillm.service import InferenceService, ModelManager

logger = logging.getLogger(__name__)


# 全局状态
class AppState:
    """应用状态"""

    model_manager: ModelManager | None = None
    inference_service: InferenceService | None = None


app_state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    logger.info("Starting miniLLM server...")
    yield
    logger.info("Shutting down miniLLM server...")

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
) -> FastAPI:
    """
    创建 FastAPI 应用

    Args:
        model_path: 模型路径
        device: 设备
        max_concurrent: 最大并发数
        max_model_len: 最大模型长度
        max_num_batched_tokens: 最大批次 token 数
        scheduling_policy: 调度策略
        enable_cors: 是否启用 CORS

    Returns:
        FastAPI 应用实例
    """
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
    app_state.model_manager = ModelManager(model_path=model_path, device=device)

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


def get_model_manager() -> ModelManager:
    """获取模型管理器"""
    if app_state.model_manager is None:
        raise RuntimeError("Model manager not initialized")
    return app_state.model_manager


def get_inference_service() -> InferenceService:
    """获取推理服务"""
    if app_state.inference_service is None:
        raise RuntimeError("Inference service not initialized")
    return app_state.inference_service
