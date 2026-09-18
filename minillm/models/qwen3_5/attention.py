import torch
import torch.nn as nn

from minillm.attention import paged_attention
from minillm.config.qwen3_5_config import Qwen3_5Config
from minillm.layers.rms_norm import Qwen3_5RMSNorm
from minillm.layers.rotary_embedding import apply_rotary_pos_emb


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    用于 GQA (Grouped Query Attention) 的 KV 重复

    将 (batch, num_key_value_heads, seqlen, head_dim)
    扩展为 (batch, num_attention_heads, seqlen, head_dim)

    等价于 torch.repeat_interleave(x, dim=1, repeats=n_rep)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class Qwen3_5Attention(nn.Module):
    """
    Qwen3.5 的多头注意力机制

    特点：
    1. 使用 GQA (Grouped Query Attention)
    2. q_proj 输出双倍维度（用于 gate 机制）
    3. 对 query 和 key 使用 RMSNorm
    4. 注意力输出通过 sigmoid(gate) 进行门控
    """

    def __init__(self, config: Qwen3_5Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        # Q 投影：输出 2 倍维度（一半用于 query，一半用于 gate）
        self.q_proj = nn.Linear(
            self.hidden_size,
            self.num_heads * self.head_dim * 2,
            bias=config.attention_bias,
        )

        # K, V 投影：使用 num_key_value_heads（GQA）
        self.k_proj = nn.Linear(
            self.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.v_proj = nn.Linear(
            self.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )

        # 输出投影
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim,
            self.hidden_size,
            bias=config.attention_bias,
        )

        # Query 和 Key 的 RMSNorm（在 head_dim 维度上）
        self.q_norm = Qwen3_5RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3_5RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        block_tables: torch.Tensor | None = None,
        context_lens: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        key_cache: torch.Tensor | None = None,
        value_cache: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """
        Args:
            hidden_states: [batch, seq_len, hidden_size] 或 [num_tokens, hidden_size] (paged attention)
            position_embeddings: (cos, sin) 每个都是 [batch, seq_len, rotary_dim]
            attention_mask: [batch, 1, seq_len, seq_len] 或 None
            past_key_value: 之前的 (key_cache, value_cache) 或 None (传统方式)
            block_tables: [batch_size, max_num_blocks] (paged attention)
            context_lens: [batch_size] (paged attention)
            cu_seqlens: [batch_size + 1] (paged attention)
            key_cache: [num_blocks, block_size, num_kv_heads, head_dim] (paged attention)
            value_cache: [num_blocks, block_size, num_kv_heads, head_dim] (paged attention)

        Returns:
            (attn_output, new_past_key_value):
                attn_output: [batch, seq_len, hidden_size] 或 [num_tokens, hidden_size]
                new_past_key_value: (key_states, value_states) 用于下次生成 (传统方式)
        """
        # 检测是否使用 Paged Attention
        use_paged_attention = (
            block_tables is not None
            and context_lens is not None
            and cu_seqlens is not None
            and key_cache is not None
            and value_cache is not None
        )

        if use_paged_attention:
            return self._forward_paged_attention(
                hidden_states,
                position_embeddings,
                block_tables,
                context_lens,
                cu_seqlens,
                key_cache,
                value_cache,
            )
        return self._forward_traditional(
            hidden_states, position_embeddings, attention_mask, past_key_value
        )

    def _forward_traditional(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """传统 KV cache 的 forward 实现"""
        batch_size, seq_len, _ = hidden_states.shape

        # Q 投影并分离 query 和 gate
        q_proj_output = self.q_proj(hidden_states)  # [batch, seq_len, num_heads * head_dim * 2]
        q_proj_output = q_proj_output.view(batch_size, seq_len, self.num_heads, self.head_dim * 2)
        query_states, gate = torch.chunk(
            q_proj_output, 2, dim=-1
        )  # 各自 [batch, seq_len, num_heads, head_dim]

        # Gate 重塑为 [batch, seq_len, num_heads * head_dim]
        gate = gate.reshape(batch_size, seq_len, -1)

        # 应用 Q 和 K 的 RMSNorm，然后转置为 [batch, num_heads, seq_len, head_dim]
        query_states = self.q_norm(query_states).transpose(1, 2)

        key_states = self.k_proj(hidden_states).view(
            batch_size, seq_len, self.num_key_value_heads, self.head_dim
        )
        key_states = self.k_norm(key_states).transpose(1, 2)

        value_states = (
            self.v_proj(hidden_states)
            .view(batch_size, seq_len, self.num_key_value_heads, self.head_dim)
            .transpose(1, 2)
        )

        # 应用 RoPE
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        # 处理 KV cache
        if past_key_value is not None:
            key_cache, value_cache = past_key_value
            key_states = torch.cat([key_cache, key_states], dim=2)
            value_states = torch.cat([value_cache, value_states], dim=2)

        # 保存新的 KV cache
        new_kv_cache = (key_states, value_states)

        # GQA：将 KV 重复到与 query 相同的头数
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        # 计算注意力
        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) * self.scaling

        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        # Softmax（使用 float32 提高数值稳定性）
        attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(
            query_states.dtype
        )

        # Dropout（训练时）
        attn_weights = torch.nn.functional.dropout(
            attn_weights, p=self.attention_dropout, training=self.training
        )

        # 计算输出
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(batch_size, seq_len, -1)

        # 应用 gate 机制
        attn_output = attn_output * torch.sigmoid(gate)

        # 输出投影
        attn_output = self.o_proj(attn_output)

        return attn_output, new_kv_cache

    def _forward_paged_attention(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        block_tables: torch.Tensor,
        context_lens: torch.Tensor,
        cu_seqlens: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """Paged Attention 的 forward 实现"""
        num_tokens = hidden_states.shape[0]

        # Q 投影并分离 query 和 gate
        q_proj_output = self.q_proj(hidden_states)  # [num_tokens, num_heads * head_dim * 2]
        q_proj_output = q_proj_output.view(num_tokens, self.num_heads, self.head_dim * 2)
        query_states, gate = torch.chunk(
            q_proj_output, 2, dim=-1
        )  # 各自 [num_tokens, num_heads, head_dim]

        # Gate 重塑为 [num_tokens, num_heads * head_dim]
        gate = gate.reshape(num_tokens, -1)

        # 应用 Q 和 K 的 RMSNorm
        query_states = self.q_norm(query_states)  # [num_tokens, num_heads, head_dim]

        key_states = self.k_proj(hidden_states).view(
            num_tokens, self.num_key_value_heads, self.head_dim
        )
        key_states = self.k_norm(key_states)  # [num_tokens, num_kv_heads, head_dim]

        value_states = self.v_proj(hidden_states).view(
            num_tokens, self.num_key_value_heads, self.head_dim
        )  # [num_tokens, num_kv_heads, head_dim]

        # 应用 RoPE
        # position_embeddings 需要调整形状以匹配 [num_tokens, ...]
        cos, sin = position_embeddings
        # 添加 num_heads 维度用于 apply_rotary_pos_emb
        query_states_4d = query_states.unsqueeze(0).transpose(
            1, 2
        )  # [1, num_heads, num_tokens, head_dim]
        key_states_4d = key_states.unsqueeze(0).transpose(
            1, 2
        )  # [1, num_kv_heads, num_tokens, head_dim]

        query_states_4d, key_states_4d = apply_rotary_pos_emb(
            query_states_4d, key_states_4d, cos, sin
        )

        # 转回 [num_tokens, num_heads, head_dim]
        query_states = query_states_4d.transpose(1, 2).squeeze(0)
        key_states = key_states_4d.transpose(1, 2).squeeze(0)

        # 使用 Paged Attention 计算
        # 获取当前层的 KV cache
        layer_key_cache = key_cache[
            self.layer_idx
        ]  # [num_blocks, block_size, num_kv_heads, head_dim]
        layer_value_cache = value_cache[self.layer_idx]

        attn_output = paged_attention(
            query=query_states,
            key=key_states,
            value=value_states,
            key_cache=layer_key_cache,
            value_cache=layer_value_cache,
            block_tables=block_tables,
            context_lens=context_lens,
            cu_seqlens=cu_seqlens,
            block_size=layer_key_cache.shape[1],  # block_size
            scale=self.scaling,
            num_kv_groups=self.num_key_value_groups,
        )  # [num_tokens, num_heads, head_dim]

        # 重塑为 [num_tokens, num_heads * head_dim]
        attn_output = attn_output.reshape(num_tokens, -1)

        # 应用 gate 机制
        attn_output = attn_output * torch.sigmoid(gate)

        # 输出投影
        attn_output = self.o_proj(attn_output)

        return attn_output, None  # Paged Attention 不返回传统 KV cache
