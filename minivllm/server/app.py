"""FastAPI 应用装配：生命周期、中间件、异常映射、路由注册、模型加载。"""

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from minivllm.distributed.context import init_distributed
from minivllm.loader import load_model
from minivllm.server.routes import router
from minivllm.server.state import app_state
from minivllm.service import InferenceService
from minivllm.tokenizer import TokenizerWrapper

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """停机：先让 worker 退出（TP 下它会广播 Shutdown），再释放模型。

    process group 不在这里销毁——非 driver rank 不走 lifespan，
    而 `launcher.run_server` 的 finally 在所有 rank 上都会执行。
    """
    yield
    if app_state.inference_service is not None:
        app_state.inference_service.shutdown()
    app_state.inference_service = None
    app_state.tokenizer = None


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
    """创建并初始化 FastAPI 应用（会在此加载模型、启动 worker 线程）。"""
    # 必须在模型加载之前：各切分层在构造时就要知道自己的 rank 与 world_size
    tp_ctx = init_distributed(tp_size=tensor_parallel_size, backend=tp_backend, device=device)
    if tp_ctx is not None:
        device = tp_ctx.device  # 具体到 cuda:N，否则 KV cache 会落到 device 0

    app = FastAPI(
        title="mini-vllm Inference Server",
        description="OpenAI-compatible inference server for mini-vllm",
        version="0.1.0",
        lifespan=lifespan,
    )

    if enable_cors:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        start = time.time()
        response = await call_next(request)
        logger.info(
            "%s %s - %d - %.3fs",
            request.method,
            request.url.path,
            response.status_code,
            time.time() - start,
        )
        return response

    @app.exception_handler(ValueError)
    async def bad_request(_request: Request, exc: ValueError):
        return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})

    @app.exception_handler(Exception)
    async def internal_error(_request: Request, exc: Exception):
        logger.error("未处理异常: %s", exc, exc_info=True)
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

    app.include_router(router)

    logger.info("加载模型: %s", model_path)
    model = load_model(
        model_path,
        device=device,
        tp_rank=tp_ctx.rank if tp_ctx is not None else 0,
        tp_size=tp_ctx.world_size if tp_ctx is not None else 1,
    )
    tokenizer = TokenizerWrapper(model_path)
    app_state.tokenizer = tokenizer
    app_state.model_name = Path(model_path).name

    logger.info("初始化推理服务")
    app_state.inference_service = InferenceService(
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_concurrent=max_concurrent,
        max_model_len=max_model_len,
        max_num_batched_tokens=max_num_batched_tokens,
        scheduling_policy=scheduling_policy,
    )
    logger.info("服务就绪")
    return app
