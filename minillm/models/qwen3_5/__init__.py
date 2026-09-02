"""Qwen3.5 模型实现"""

from minillm.config.qwen3_5_config import Qwen3_5Config
from minillm.models import register_model

from .decoder import Qwen3_5DecoderLayer
from .model import Qwen3_5ForCausalLM, Qwen3_5Model

# 注册模型和配置类（使用 HuggingFace 中的实际架构名）
register_model("Qwen3_5ForConditionalGeneration", Qwen3_5Config)(Qwen3_5ForCausalLM)

__all__ = ["Qwen3_5Model", "Qwen3_5ForCausalLM", "Qwen3_5Config", "Qwen3_5DecoderLayer"]
