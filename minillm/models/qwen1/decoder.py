import torch
import torch.nn as nn

from minillm.config.model_config import ModelConfig
from minillm.layers.mlp import SwiGLU_MLP
from minillm.layers.rms_norm import RMSNorm
from minillm.models.qwen1.attention import QwenAttention


class QwenDecoderLayer(nn.Module):
    """
    Qwen1 的 Decoder Layer

    结构:
    1. residual = hidden_states
    2. hidden_states = ln_1(hidden_states)
    3. hidden_states = attention(hidden_states) + residual
    4. residual = hidden_states
    5. hidden_states = ln_2(hidden_states)
    6. hidden_states = mlp(hidden_states) + residual
    """

    def __init__(self, config: ModelConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.layer_idx = layer_idx

        # Attention
        self.self_attn = QwenAttention(config, layer_idx)

        # MLP (使用公共的 SwiGLU_MLP!)
        self.mlp = SwiGLU_MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size // 2,  # Qwen1 使用 intermediate_size // 2
            hidden_act="silu",
            bias=False,
        )

        # RMSNorm
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """
        Args:
            hidden_states: [batch, seq_len, hidden_size]
            attention_mask: [1, 1, query_len, key_len]
            past_key_value: (key_cache, value_cache) 或 None
            use_cache: 是否返回 KV cache

        Returns:
            (hidden_states, new_past_key_value)
        """
        # Attention 部分
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, new_past_key_value = self.self_attn(
            hidden_states, attention_mask, past_key_value, use_cache
        )
        hidden_states = hidden_states + residual

        # MLP 部分
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = hidden_states + residual

        return hidden_states, new_past_key_value
