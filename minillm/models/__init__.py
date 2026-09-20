from minillm.models.base_model import BaseModel

# 全局注册表
_MODEL_REGISTRY: dict[str, type[BaseModel]] = {}
_CONFIG_REGISTRY: dict[str, type] = {}


def register_model(architecture: str, config_class: type | None = None):
    """
    装饰器：注册模型类和对应的配置类

    Usage:
        @register_model("LlamaForCausalLM", LlamaConfig)
        class LlamaForCausalLM(nn.Module):
            ...
    """

    def decorator(model_class: type[BaseModel]) -> type[BaseModel]:
        if architecture in _MODEL_REGISTRY:
            raise ValueError(f"Architecture '{architecture}' already registered")

        _MODEL_REGISTRY[architecture] = model_class

        # 注册配置类（如果提供）
        if config_class is not None:
            _CONFIG_REGISTRY[architecture] = config_class

        return model_class

    return decorator


def get_model_class(architecture: str) -> type[BaseModel]:
    """根据架构名获取模型类"""
    if architecture not in _MODEL_REGISTRY:
        raise ValueError(
            f"Architecture '{architecture}' not supported. "
            f"Available: {list(_MODEL_REGISTRY.keys())}"
        )

    return _MODEL_REGISTRY[architecture]


def get_config_class(architecture: str) -> type | None:
    """根据架构名获取配置类"""
    return _CONFIG_REGISTRY.get(architecture)


def list_supported_architectures() -> list[str]:
    """列出所有支持的架构"""
    return list(_MODEL_REGISTRY.keys())


# 导入模型以触发注册（必须在函数定义之后）
# ruff: noqa: E402
from . import (
    qwen,  # noqa: E402
    qwen3_5,  # noqa: E402
)

# 保持向后兼容：从 qwen 导出 QWenLMHeadModel
from .qwen import QWenLMHeadModel  # noqa: E402

__all__ = [
    "register_model",
    "get_model_class",
    "get_config_class",
    "list_supported_architectures",
    "QWenLMHeadModel",
]
