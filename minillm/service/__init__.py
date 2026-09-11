"""Service layer for miniLLM inference."""

from minillm.service.inference_service import InferenceService
from minillm.service.model_manager import ModelManager

__all__ = ["ModelManager", "InferenceService"]
