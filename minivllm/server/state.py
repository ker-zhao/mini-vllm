"""进程级单例：服务只加载一个模型，路由通过这里拿到它。

放在独立模块而不是直接挂在 `app` 上，是为了让路由模块不依赖 FastAPI 实例，
同时便于测试替换（`app_state.inference_service = ...`）。
"""

from minivllm.service import InferenceService
from minivllm.tokenizer import TokenizerWrapper


class AppState:
    """应用状态（单进程单模型）。"""

    inference_service: InferenceService | None = None
    model_name: str = ""
    tokenizer: TokenizerWrapper | None = None


app_state = AppState()


def get_inference_service() -> InferenceService:
    if app_state.inference_service is None:
        raise RuntimeError("InferenceService 尚未初始化")
    return app_state.inference_service


def get_tokenizer():
    if app_state.tokenizer is None:
        raise RuntimeError("Tokenizer 尚未初始化")
    return app_state.tokenizer
