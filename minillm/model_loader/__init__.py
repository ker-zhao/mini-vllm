"""模型加载工具"""

from .default_loader import DefaultModelLoader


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
        >>> from minillm import load_model
        >>> model = load_model("Qwen/Qwen-1_8B", device="cuda")
    """
    loader = DefaultModelLoader(**kwargs)
    return loader.load_model(model_path, device=device)


__all__ = [
    "load_model",
    "DefaultModelLoader",
]
