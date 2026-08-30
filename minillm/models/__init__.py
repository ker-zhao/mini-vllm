import torch.nn as nn

# 全局注册表
_MODEL_REGISTRY: dict[str, type[nn.Module]] = {}


def register_model(architecture: str):
    """
    装饰器：注册模型类

    Usage:
        @register_model("LlamaForCausalLM")
        class LlamaForCausalLM(nn.Module):
            ...
    """

    def decorator(model_class: type[nn.Module]) -> type[nn.Module]:
        if architecture in _MODEL_REGISTRY:
            raise ValueError(f"Architecture '{architecture}' already registered")

        _MODEL_REGISTRY[architecture] = model_class
        return model_class

    return decorator


def get_model_class(architecture: str) -> type[nn.Module]:
    """根据架构名获取模型类"""
    if architecture not in _MODEL_REGISTRY:
        raise ValueError(
            f"Architecture '{architecture}' not supported. "
            f"Available: {list(_MODEL_REGISTRY.keys())}"
        )

    return _MODEL_REGISTRY[architecture]


def list_supported_architectures() -> list[str]:
    """列出所有支持的架构"""
    return list(_MODEL_REGISTRY.keys())


# 导入模型以触发注册（必须在函数定义之后）
# ruff: noqa: E402
from . import (
    qwen,  # noqa: E402
    qwen3_5,  # noqa: E402
)
