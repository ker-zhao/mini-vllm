"""dtype 解析工具"""

import torch

DEFAULT_DTYPE = torch.float16


def resolve_dtype(
    dtype: torch.dtype | str | None,
    default: torch.dtype = DEFAULT_DTYPE,
    *,
    fallback_from: object | None = None,
) -> torch.dtype:
    """
    将 dtype 描述（torch.dtype 或字符串）解析为 torch.dtype。

    优先使用显式传入的 dtype；未提供时尝试从 fallback_from 的
    ``torch_dtype`` 属性读取；都拿不到则使用 default。

    Args:
        dtype: 显式 dtype，可为 torch.dtype、字符串或 None
        default: 兜底 dtype
        fallback_from: 用于回退读取 torch_dtype 的对象（如 model_config）

    Returns:
        解析出的 torch.dtype

    Example:
        >>> resolve_dtype(None, fallback_from=model_config)   # 用 config 的 torch_dtype
        torch.float16
        >>> resolve_dtype(torch.float32)
        torch.float32
    """
    if dtype is None and fallback_from is not None:
        dtype = getattr(fallback_from, "torch_dtype", None)

    if isinstance(dtype, torch.dtype):
        return dtype

    if isinstance(dtype, str):
        resolved = getattr(torch, dtype, None)
        if isinstance(resolved, torch.dtype):
            return resolved

    return default
