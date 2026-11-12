"""Triton 算子的启用开关

``minivllm.layers`` 中的模块通过 :func:`use_triton_ops` 在 Triton 实现与
torch 参考实现之间切换，出问题时可一键回退定位。
"""

import os

import torch

ENV_VAR = "MINIVLLM_USE_TRITON_OPS"

_ENABLED_VALUES = {"1", "true", "yes", "on"}
_DISABLED_VALUES = {"0", "false", "no", "off"}

_cache: bool | None = None
_override: bool | None = None


def _resolve_from_env() -> bool:
    raw = os.environ.get(ENV_VAR, "").strip().lower()
    if not raw:
        return True  # 默认启用
    if raw in _ENABLED_VALUES:
        return True
    if raw in _DISABLED_VALUES:
        return False
    raise ValueError(
        f"{ENV_VAR} 的取值无法识别: {raw!r}，"
        f"可选 {sorted(_ENABLED_VALUES | _DISABLED_VALUES)} 或留空（默认启用）"
    )


def use_triton_ops() -> bool:
    """
    是否用 Triton 实现替代 ``minivllm.layers`` 中的 torch 实现。

    由环境变量 ``MINIVLLM_USE_TRITON_OPS`` 控制（留空默认启用）。
    CPU 上始终返回 False —— Triton kernel 只能跑在 CUDA 上。
    """
    if _override is not None:
        return _override and torch.cuda.is_available()

    global _cache
    if _cache is None:
        _cache = _resolve_from_env()
    return _cache and torch.cuda.is_available()


def set_triton_ops(enabled: bool | None) -> None:
    """
    强制启用/禁用（None 表示恢复读环境变量）。

    主要供测试在两条路径之间切换使用。
    """
    global _override
    _override = enabled
