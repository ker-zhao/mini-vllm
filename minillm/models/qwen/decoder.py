import torch
import torch.nn as nn

from minillm.config.model_config import ModelConfig
from minillm.layers.mlp import SwiGLU_MLP
from minillm.layers.rms_norm import RMSNorm
from minillm.models.qwen.attention import QwenAttention


class QwenDecoderLayer(nn.Module):
    """
    Qwen 的 Decoder Layer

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
            intermediate_size=config.intermediate_size // 2,  # Qwen 使用 intermediate_size // 2
            hidden_act="silu",
            bias=False,
        )

        # RMSNorm
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        block_tables: torch.Tensor | None = None,
        context_lens: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """
        Args:
            hidden_states: [batch, seq_len, hidden_size] 或 [num_tokens, hidden_size]
            attention_mask: [1, 1, query_len, key_len] 或 None
            past_key_value: (key_cache, value_cache) 或 None (传统方式)
            use_cache: 是否返回 KV cache
            block_tables: [batch_size, max_num_blocks] (paged attention)
            context_lens: [batch_size] (paged attention)
            cu_seqlens: [batch_size + 1] (paged attention, cumulative sequence lengths)

        Returns:
            (hidden_states, new_past_key_value)
        """
        # Attention 部分
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        # 检测是否使用 Paged Attention
        if (
            block_tables is not None
            and isinstance(past_key_value, tuple)
            and len(past_key_value) == 2
        ):
            # Paged Attention: past_key_value 是 (key_cache, value_cache) 物理缓存
            key_cache, value_cache = past_key_value
            hidden_states, new_past_key_value = self.self_attn(
                hidden_states,
                attention_mask=None,
                past_key_value=None,
                use_cache=False,
                block_tables=block_tables,
                context_lens=context_lens,
                cu_seqlens=cu_seqlens,
                key_cache=key_cache,
                value_cache=value_cache,
            )
        else:
            # 传统方式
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
