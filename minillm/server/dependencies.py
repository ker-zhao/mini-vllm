"""Dependency injection for FastAPI routes."""

from minillm.service import InferenceService, ModelManager


# 全局状态
class AppState:
    """应用状态"""

    model_manager: ModelManager | None = None
    inference_service: InferenceService | None = None


app_state = AppState()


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
