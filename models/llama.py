import torch
import torch.nn as nn
from typing import Set, Generator, Tuple

from . import register_model
from .base_model import BaseModel
from ..config.model_config import ModelConfig
from ..utils.logger import init_logger

logger = init_logger(__name__)

@register_model("LlamaForCausalLM")
class LlamaForCausalLM(BaseModel):
    """Llama模型（Week 9简化版）"""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # Week 9: 只定义参数，不实现完整forward
        self.embed_tokens = nn.Embedding(
            config.vocab_size,
            config.hidden_size
        )

        # 简化：用ModuleList占位
        self.layers = nn.ModuleList([
            self._build_layer(config)
            for _ in range(config.num_hidden_layers)
        ])

        self.norm = nn.LayerNorm(config.hidden_size)

        self.lm_head = nn.Linear(
            config.hidden_size,
            config.vocab_size,
            bias=False
        )

    def _build_layer(self, config: ModelConfig) -> nn.Module:
        """构建单个Transformer层（简化版）"""
        # Week 9: 用简单的nn.Module占位
        layer = nn.Module()

        # 注意力层参数
        layer.self_attn_q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        layer.self_attn_k_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        layer.self_attn_v_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        layer.self_attn_o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

        # FFN层参数
        layer.mlp_gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        layer.mlp_up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        layer.mlp_down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

        # LayerNorm
        layer.input_layernorm = nn.LayerNorm(config.hidden_size)
        layer.post_attention_layernorm = nn.LayerNorm(config.hidden_size)

        return layer

    def load_weights(
        self,
        weights_iterator: Generator[Tuple[str, torch.Tensor], None, None]
    ) -> Set[str]:
        """加载权重"""
        loaded_params = set()

        for hf_name, tensor in weights_iterator:
            # 处理权重名称映射
            our_name = self._map_weight_name(hf_name)

            if our_name is None:
                # 跳过不需要的权重
                continue

            # 获取对应的参数
            try:
                param = self._get_parameter_by_name(our_name)
            except AttributeError:
                logger.warning(f"Parameter not found: {our_name} (from {hf_name})")
                continue

            # 检查形状
            if param.shape != tensor.shape:
                raise ValueError(
                    f"Shape mismatch for {our_name}: "
                    f"expected {param.shape}, got {tensor.shape}"
                )

            # 复制权重
            param.data.copy_(tensor)
            loaded_params.add(our_name)

        return loaded_params

    def _map_weight_name(self, hf_name: str) -> str:
        """HuggingFace权重名 → 我们的参数名"""
        # 去掉"model."前缀
        if hf_name.startswith("model."):
            hf_name = hf_name[6:]

        # 映射规则
        name = hf_name
        name = name.replace("self_attn.q_proj", "self_attn_q_proj")
        name = name.replace("self_attn.k_proj", "self_attn_k_proj")
        name = name.replace("self_attn.v_proj", "self_attn_v_proj")
        name = name.replace("self_attn.o_proj", "self_attn_o_proj")
        name = name.replace("mlp.gate_proj", "mlp_gate_proj")
        name = name.replace("mlp.up_proj", "mlp_up_proj")
        name = name.replace("mlp.down_proj", "mlp_down_proj")

        return name

    def _get_parameter_by_name(self, name: str) -> nn.Parameter:
        """根据名称获取参数"""
        parts = name.split(".")

        obj = self
        for part in parts:
            if part.isdigit():
                obj = obj[int(part)]
            else:
                obj = getattr(obj, part)

        return obj

    def forward(self, input_ids: torch.Tensor, **kwargs) -> torch.Tensor:
        """前向传播（Week 9 Day 1暂不实现）"""
        raise NotImplementedError("Forward pass will be implemented in Day 2")
