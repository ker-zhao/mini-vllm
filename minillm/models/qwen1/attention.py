import torch
import torch.nn as nn

from minillm.config.model_config import ModelConfig
from minillm.layers.rotary_embedding import RotaryEmbedding, apply_rotary_pos_emb


class QwenAttention(nn.Module):
    """
    Qwen1 的多头注意力机制 (MHA)

    特点：
    1. 使用标准 MHA（不是 GQA）
    2. 使用 c_attn（合并的 QKV 投影）
    3. 应用 RoPE 位置编码
    """

    def __init__(self, config: ModelConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.scaling = self.head_dim**-0.5

        # Qwen 的注意力层使用 c_attn（合并的 QKV）
        self.c_attn = nn.Linear(config.hidden_size, config.hidden_size * 3, bias=True)
        self.c_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

        # RoPE
        self.rotary_emb = RotaryEmbedding(
            self.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_theta,
        )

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
            (output, new_past_key_value):
                output: [batch, seq_len, hidden_size]
                new_past_key_value: (key, value) 如果 use_cache=True
        """
        batch_size, seq_length, _ = hidden_states.shape

        # 1. 获取 QKV (合并的)
        qkv = self.c_attn(hidden_states)  # [batch, seq, 3*hidden_size]

        # 2. 拆分为 Q, K, V
        q, k, v = qkv.split(self.hidden_size, dim=-1)

        # 3. Reshape 为 multi-head 格式
        q = q.view(batch_size, seq_length, self.num_heads, self.head_dim)
        k = k.view(batch_size, seq_length, self.num_heads, self.head_dim)
        v = v.view(batch_size, seq_length, self.num_heads, self.head_dim)

        # 转置为 [batch, num_heads, seq, head_dim]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # 4. 应用 RoPE (在拼接 cache 之前)
        past_length = 0
        if past_key_value is not None:
            past_length = past_key_value[0].shape[2]

        # 生成 position_ids
        position_ids = torch.arange(
            past_length, past_length + seq_length, dtype=torch.long, device=hidden_states.device
        )
        position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)

        # 获取 cos 和 sin
        cos, sin = self.rotary_emb(v, position_ids)

        # 应用 RoPE
        q, k = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)

        # 5. 如果有 past_key_value，拼接
        if past_key_value is not None:
            past_k, past_v = past_key_value
            k = torch.cat([past_k, k], dim=2)  # [batch, heads, past_seq+seq, head_dim]
            v = torch.cat([past_v, v], dim=2)

        # 6. 保存新的 cache
        new_past_key_value = (k, v) if use_cache else None

        # 7. 计算 attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scaling

        # 8. 应用 mask
        scores = scores + attention_mask

        # 9. Softmax
        attn_weights = torch.nn.functional.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)

        # 10. 乘以 V
        output = torch.matmul(attn_weights, v)

        # 11. Reshape 回来
        output = output.transpose(1, 2).contiguous()
        output = output.view(batch_size, seq_length, self.hidden_size)

        # 12. 通过 c_proj
        output = self.c_proj(output)

        return output, new_past_key_value
