"""模型加载工具"""

import torch

from .default_loader import DefaultModelLoader


def load_model(
    model_path: str,
    device: str = "cuda",
    dtype: torch.dtype | None = None,
    **kwargs,
):
    """
    加载模型的便捷函数

    Args:
        model_path: 模型路径或 HuggingFace ID
        device: 目标设备 ("cuda", "cpu")
        dtype: 目标数据类型；None 时使用 config 中的 torch_dtype
        **kwargs: 其他加载器参数（如 tp_rank, tp_size）

    Returns:
        加载完成的模型

    Example:
        >>> from minillm import load_model
        >>> model = load_model("Qwen/Qwen-1_8B", device="cuda")
        >>> model = load_model("Qwen/Qwen-1_8B", device="cuda", dtype=torch.float32)
    """
    loader = DefaultModelLoader(**kwargs)
    return loader.load_model(model_path, device=device, dtype=dtype)


__all__ = [
    "load_model",
    "DefaultModelLoader",
]
