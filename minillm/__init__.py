"""Mini LLM Inference Engine"""

__version__ = "0.1.0"

# 导入所有模块
from .generation import GenerationRequest, Generator
from .model_loader import load_model
from .model_loader.default_loader import DefaultModelLoader
from .models import get_model_class, list_supported_architectures, register_model
from .tokenizer import TokenizerWrapper

__all__ = [
    # 核心 API
    "load_model",
    # 生成
    "Generator",
    "GenerationRequest",
    # Tokenizer
    "TokenizerWrapper",
    # 高级 API
    "DefaultModelLoader",
    # 模型注册（高级）
    "register_model",
    "get_model_class",
    "list_supported_architectures",
]
