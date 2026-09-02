"""
Qwen1 模型实现（模块化版本）

提供 Qwen1 (QWenLMHeadModel) 架构的完整实现
"""

from minillm.config.model_config import ModelConfig
from minillm.models import register_model
from minillm.models.qwen1.attention import QwenAttention
from minillm.models.qwen1.decoder import QwenDecoderLayer
from minillm.models.qwen1.model import QWenLMHeadModel

# 注册模型
register_model("QWenLMHeadModel", ModelConfig)(QWenLMHeadModel)

__all__ = [
    "QWenLMHeadModel",
    "QwenDecoderLayer",
    "QwenAttention",
]
