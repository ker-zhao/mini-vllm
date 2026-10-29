import torch
import torch.nn as nn

from minillm.config import Qwen3_5Config
from minillm.layers.gdn_attention import Qwen3_5GatedDeltaNet
from minillm.layers.mlp import SwiGLU_MLP
from minillm.layers.rms_norm import Qwen3_5RMSNorm
from minillm.models.qwen3_5.attention import Qwen3_5Attention


class Qwen3_5DecoderLayer(nn.Module):
    """
    Qwen3.5 的 Decoder Layer

    根据 layer_type 使用不同的注意力机制：
    - "full_attention": 标准的多头注意力
    - "linear_attention": GatedDeltaNet 线性注意力
    """

    def __init__(self, config: Qwen3_5Config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.layer_idx = layer_idx

        # 根据配置选择注意力类型
        self.block_type = config.layer_types[layer_idx]

        if self.block_type == "linear_attention":
            self.linear_attn = Qwen3_5GatedDeltaNet(config, layer_idx)
        elif self.block_type == "full_attention":
            self.self_attn = Qwen3_5Attention(config, layer_idx)
        else:
            raise ValueError(f"Unknown block type: {self.block_type}")

        # MLP（与 Qwen1 同一实现，只是不接张量并行：Qwen3.5 尚未接入 TP）
        self.mlp = SwiGLU_MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            bias=False,
            parallel=False,
        )

        # LayerNorm
        self.input_layernorm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        block_tables: torch.Tensor | None = None,
        context_lens: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """
        Args:
            hidden_states: [batch, seq_len, hidden_size] 或 [num_tokens, hidden_size]
            position_embeddings: (cos, sin) for RoPE，仅 full_attention 使用
            attention_mask: attention mask
            past_key_value: 上一层的缓存，格式根据注意力类型不同而不同
                - full_attention: (key_cache, value_cache) 或 paged 物理缓存对
                - linear_attention: (conv_state, recurrent_state)
            block_tables: [batch_size, max_num_blocks] (paged attention)
            context_lens: [batch_size] (paged attention)
            cu_seqlens: [batch_size + 1] (paged attention)

        Returns:
            (hidden_states, new_past_key_value)
        """
        residual = hidden_states

        # Pre-normalization
        hidden_states = self.input_layernorm(hidden_states)

        # Attention
        if self.block_type == "linear_attention":
            hidden_states, new_kv_cache = self.linear_attn(
                hidden_states,
                attention_mask=attention_mask,
                past_key_value=past_key_value,
            )
        else:  # full_attention
            # 检测是否使用 Paged Attention
            if block_tables is not None:
                # Paged Attention: past_key_value 是 (key_cache, value_cache) 物理缓存
                if past_key_value is None:
                    raise ValueError("Paged attention requires (key_cache, value_cache) cache")
                key_cache, value_cache = past_key_value
                hidden_states, new_kv_cache = self.self_attn(
                    hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    past_key_value=None,  # 不使用传统 KV cache
                    block_tables=block_tables,
                    context_lens=context_lens,
                    cu_seqlens=cu_seqlens,
                    key_cache=key_cache,
                    value_cache=value_cache,
                )
            else:
                # 传统方式
                hidden_states, new_kv_cache = self.self_attn(
                    hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    past_key_value=past_key_value,
                )

        # Residual connection
        hidden_states = residual + hidden_states

        # MLP with residual
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states, new_kv_cache
