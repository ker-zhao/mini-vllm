"""Mini LLM Inference Engine"""

__version__ = "0.1.0"

# 导入所有模块
from .generation import GenerationRequest, Generator
from .model_loader.default_loader import DefaultModelLoader
from .models import get_model_class, list_supported_architectures, register_model
from .tokenizer import TokenizerWrapper


def load_model(model_path: str, device: str = "cuda", **kwargs):
    """
    加载模型的便捷函数

    Args:
        model_path: 模型路径或 HuggingFace ID
        device: 目标设备 ("cuda", "cpu")
        **kwargs: 其他加载器参数

    Returns:
        加载完成的模型

    Example:
        >>> model = load_model("Qwen/Qwen-1_8B", device="cuda")
    """
    loader = DefaultModelLoader(**kwargs)
    return loader.load_model(model_path, device=device)


__all__ = [
    # 核心 API
    "load_model",
    # 生成
    "Generator",
    "GenerationRequest",
    # Tokenizer
    "TokenizerWrapper",
    # 模型注册（高级）
    "register_model",
    "get_model_class",
    "list_supported_architectures",
]
