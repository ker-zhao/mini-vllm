from .base_loader import BaseModelLoader
from .default_loader import DefaultModelLoader
from .exceptions import (
    ArchitectureNotSupportedError,
    ConfigurationError,
    ModelLoaderError,
    ModelNotFoundError,
    WeightLoadingError,
)


def get_model_loader(loader_type: str = "default", **kwargs) -> BaseModelLoader:
    """
    工厂函数：获取模型加载器

    Args:
        loader_type: 加载器类型 ("default")
        **kwargs: 传递给加载器的参数

    Returns:
        模型加载器实例
    """
    if loader_type == "default":
        return DefaultModelLoader(**kwargs)
    raise ValueError(f"Unknown loader type: {loader_type}")


def load_model(model_path: str, device: str = "cuda", **kwargs):
    """
    便捷函数：直接加载模型

    Args:
        model_path: 模型路径
        device: 目标设备
        **kwargs: 额外参数

    Returns:
        加载完成的模型
    """
    loader = get_model_loader("default", **kwargs)
    return loader.load_model(model_path, device)


__all__ = [
    "BaseModelLoader",
    "DefaultModelLoader",
    "get_model_loader",
    "load_model",
]
