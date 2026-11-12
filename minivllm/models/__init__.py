"""模型注册表：HuggingFace `config.json` 的 `architectures[0]` → (模型类, 配置类)。

显式字典而不是装饰器：加一个模型就是加一行，看代码的人不用先去理解注册机制。
"""

from minivllm.config import ModelConfig, Qwen3_5Config
from minivllm.models.base_model import BaseModel

__all__ = [
    "MODELS",
    "get_config_class",
    "get_model_class",
    "list_supported_architectures",
]

# 注意导入顺序：这两个模块只依赖 minivllm.config / layers / distributed，
# 不再回头导入本模块，因此这里不存在循环。
from minivllm.models.qwen.model import QWenLMHeadModel  # noqa: E402
from minivllm.models.qwen3_5.model import Qwen3_5ForCausalLM  # noqa: E402

MODELS: dict[str, tuple[type[BaseModel], type[ModelConfig] | type[Qwen3_5Config]]] = {
    "QWenLMHeadModel": (QWenLMHeadModel, ModelConfig),
    "Qwen3_5ForConditionalGeneration": (Qwen3_5ForCausalLM, Qwen3_5Config),
}


def get_model_class(architecture: str) -> type[BaseModel]:
    """根据架构名获取模型类。"""
    if architecture not in MODELS:
        raise ValueError(
            f"Architecture '{architecture}' not supported. Available: {list(MODELS.keys())}"
        )
    return MODELS[architecture][0]


def get_config_class(architecture: str) -> type[ModelConfig] | type[Qwen3_5Config] | None:
    """根据架构名获取配置类（未登记时返回 None，由调用方回退到 ModelConfig）。"""
    entry = MODELS.get(architecture)
    return entry[1] if entry else None


def list_supported_architectures() -> list[str]:
    """列出所有支持的架构。"""
    return list(MODELS)
