"""Qwen3.5 模型实现（混合架构：GDN 线性注意力 + 标准注意力）。"""

from minivllm.config import Qwen3_5Config

from .decoder import Qwen3_5DecoderLayer
from .model import Qwen3_5ForCausalLM, Qwen3_5Model

__all__ = ["Qwen3_5Model", "Qwen3_5ForCausalLM", "Qwen3_5Config", "Qwen3_5DecoderLayer"]
