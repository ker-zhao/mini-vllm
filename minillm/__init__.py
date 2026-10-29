"""Mini LLM Inference Engine"""

__version__ = "0.1.0"

# 导入所有模块
from .engine import Engine
from .generator import Generator
from .loader import DefaultModelLoader, load_model
from .model_runner import ModelRunner
from .models import get_model_class, list_supported_architectures, register_model
from .scheduler import Scheduler, SchedulerConfig, SchedulingPolicy
from .sequence import GenerationRequest, Sequence
from .tokenizer import TokenizerWrapper

__all__ = [
    # 核心 API
    "load_model",
    "Engine",
    # 生成
    "Generator",
    "GenerationRequest",
    "Sequence",
    # 调度和批处理
    "Scheduler",
    "SchedulerConfig",
    "SchedulingPolicy",
    "ModelRunner",
    # Tokenizer
    "TokenizerWrapper",
    # 高级 API
    "DefaultModelLoader",
    # 模型注册（高级）
    "register_model",
    "get_model_class",
    "list_supported_architectures",
]
