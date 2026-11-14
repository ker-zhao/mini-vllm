import torch
import torch.nn as nn

from minivllm.config import ModelConfig
from minivllm.layers.mlp import SwiGLU_MLP
from minivllm.layers.rms_norm import RMSNorm
from minivllm.models.qwen.attention import QwenAttention
from minivllm.triton_ops import fused_add_rms_norm
from minivllm.triton_ops.switch import use_triton_ops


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

    @staticmethod
    def _add_rms_norm(
        x: torch.Tensor, residual: torch.Tensor, norm: RMSNorm
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``residual += x`` 后做 RMSNorm；Triton 可用时融合成单 kernel。"""
        if use_triton_ops() and x.is_cuda:
            return fused_add_rms_norm(x, residual, norm.weight, norm.eps)
        added = x + residual
        return norm(added), added

    def forward_paged_fused(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        *,
        past_key_value: tuple[torch.Tensor, torch.Tensor],
        block_tables: torch.Tensor,
        context_lens: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_ids: torch.Tensor | None,
        decode_query_count: int | None,
        max_prefill_query_len: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Paged 路径的融合残差版本，返回 ``(MLP 输出, 待加残差)``。

        下一层的 input_layernorm 会把 ``MLP 输出 + residual`` 再融合成
        一个 add+RMSNorm kernel；模型最后一层之后由 ln_f 完成最后一次融合。
        """
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self._add_rms_norm(
                hidden_states, residual, self.input_layernorm
            )

        key_cache, value_cache = past_key_value
        attn_output, _ = self.self_attn(
            hidden_states,
            attention_mask=None,
            past_key_value=None,
            use_cache=False,
            block_tables=block_tables,
            context_lens=context_lens,
            cu_seqlens=cu_seqlens,
            key_cache=key_cache,
            value_cache=value_cache,
            position_ids=position_ids,
            decode_query_count=decode_query_count,
            max_prefill_query_len=max_prefill_query_len,
        )

        hidden_states, residual = self._add_rms_norm(
            attn_output, residual, self.post_attention_layernorm
        )
        return self.mlp(hidden_states), residual

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        block_tables: torch.Tensor | None = None,
        context_lens: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        decode_query_count: int | None = None,
        max_prefill_query_len: int | None = None,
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
                position_ids=position_ids,
                decode_query_count=decode_query_count,
                max_prefill_query_len=max_prefill_query_len,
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
