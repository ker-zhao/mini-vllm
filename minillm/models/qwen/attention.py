import torch
import torch.nn as nn

from minillm.attention.paged_attention import paged_attention_naive
from minillm.config.model_config import ModelConfig
from minillm.layers.rotary_embedding import RotaryEmbedding, apply_rotary_pos_emb


class QwenAttention(nn.Module):
    """
    Qwen 的多头注意力机制 (MHA)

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
        attention_mask: torch.Tensor | None = None,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        block_tables: torch.Tensor | None = None,
        context_lens: torch.Tensor | None = None,
        slot_mapping: torch.Tensor | None = None,
        key_cache: torch.Tensor | None = None,
        value_cache: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """
        Args:
            hidden_states: [batch, seq_len, hidden_size] 或 [num_tokens, hidden_size] (paged attention)
            attention_mask: [1, 1, query_len, key_len] 或 None
            past_key_value: (key_cache, value_cache) 或 None (传统方式)
            use_cache: 是否返回 KV cache
            block_tables: [batch_size, max_num_blocks] (paged attention)
            context_lens: [batch_size] (paged attention)
            slot_mapping: [num_tokens] (paged attention)
            key_cache: [num_blocks, block_size, num_heads, head_dim] (paged attention)
            value_cache: [num_blocks, block_size, num_heads, head_dim] (paged attention)

        Returns:
            (output, new_past_key_value):
                output: [batch, seq_len, hidden_size] 或 [num_tokens, hidden_size]
                new_past_key_value: (key, value) 如果 use_cache=True (传统方式)
        """
        # 检测是否使用 Paged Attention
        use_paged_attention = (
            block_tables is not None
            and context_lens is not None
            and slot_mapping is not None
            and key_cache is not None
            and value_cache is not None
        )

        if use_paged_attention:
            return self._forward_paged_attention(
                hidden_states,
                block_tables,
                context_lens,
                slot_mapping,
                key_cache,
                value_cache,
            )
        return self._forward_traditional(hidden_states, attention_mask, past_key_value, use_cache)

    def _forward_traditional(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """传统 KV cache 的 forward 实现"""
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

    def _forward_paged_attention(
        self,
        hidden_states: torch.Tensor,
        block_tables: torch.Tensor,
        context_lens: torch.Tensor,
        slot_mapping: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """Paged Attention 的 forward 实现"""
        num_tokens = hidden_states.shape[0]

        # 1. 获取 QKV (合并的)
        qkv = self.c_attn(hidden_states)  # [num_tokens, 3*hidden_size]

        # 2. 拆分为 Q, K, V
        q, k, v = qkv.split(self.hidden_size, dim=-1)

        # 3. Reshape 为 multi-head 格式
        q = q.view(num_tokens, self.num_heads, self.head_dim)
        k = k.view(num_tokens, self.num_heads, self.head_dim)
        v = v.view(num_tokens, self.num_heads, self.head_dim)

        # 4. 应用 RoPE
        # 需要生成 position_ids，这里假设每个 token 的位置由 context_lens 推导
        # 为简化，我们直接使用 slot_mapping 对应的位置
        # 实际上需要根据 context_lens 计算每个 token 的绝对位置

        # 计算 position_ids: 对于 paged attention，每个序列的当前位置
        # context_lens[i] 表示第 i 个序列的当前长度（包括当前 token）
        # 我们需要为每个 token 生成其在序列中的位置

        # 简化处理：使用 context_lens - 1 作为每个序列最后一个 token 的位置
        # 如果是 prefill，需要展开所有位置
        batch_size = context_lens.shape[0]

        # 为每个 token 计算其 position_id
        position_ids_list: list[int] = []
        token_idx = 0
        for i in range(batch_size):
            seq_len = int(context_lens[i].item())
            # 假设当前批次中属于序列 i 的 token 数
            # 在 paged attention 中，通常 decode 阶段每个序列贡献 1 个 token
            # prefill 阶段每个序列贡献其完整长度
            if num_tokens == batch_size:
                # Decode 阶段：每个序列 1 个 token
                position_ids_list.append(seq_len - 1)
                token_idx += 1
            else:
                # Prefill 阶段：需要更复杂的逻辑
                # 这里暂时使用简化版本
                break

        if len(position_ids_list) == num_tokens:
            position_ids = torch.tensor(
                position_ids_list, dtype=torch.long, device=hidden_states.device
            )
        else:
            # Prefill 或混合批次，需要更复杂的位置计算
            # 暂时使用 0 到 num_tokens-1
            position_ids = torch.arange(num_tokens, dtype=torch.long, device=hidden_states.device)

        # 获取 cos 和 sin
        cos, sin = self.rotary_emb(v, position_ids.unsqueeze(0))

        # 应用 RoPE - 需要调整形状
        # q, k 当前是 [num_tokens, num_heads, head_dim]
        # apply_rotary_pos_emb 期望 [batch, num_heads, seq_len, head_dim]
        q_4d = q.unsqueeze(0).transpose(1, 2)  # [1, num_heads, num_tokens, head_dim]
        k_4d = k.unsqueeze(0).transpose(1, 2)  # [1, num_heads, num_tokens, head_dim]

        q_4d, k_4d = apply_rotary_pos_emb(q_4d, k_4d, cos, sin, unsqueeze_dim=1)

        # 转回 [num_tokens, num_heads, head_dim]
        query_states = q_4d.transpose(1, 2).squeeze(0)
        key_states = k_4d.transpose(1, 2).squeeze(0)
        value_states = v  # [num_tokens, num_heads, head_dim]

        # 使用 Paged Attention 计算
        # 获取当前层的 KV cache
        layer_key_cache = key_cache[self.layer_idx]  # [num_blocks, block_size, num_heads, head_dim]
        layer_value_cache = value_cache[self.layer_idx]

        attn_output = paged_attention_naive(
            query=query_states,
            key=key_states,
            value=value_states,
            key_cache=layer_key_cache,
            value_cache=layer_value_cache,
            block_tables=block_tables,
            context_lens=context_lens,
            slot_mapping=slot_mapping,
            block_size=layer_key_cache.shape[1],
            scale=self.scaling,
            num_kv_groups=1,  # Qwen 使用标准 MHA，不是 GQA
        )  # [num_tokens, num_heads, head_dim]

        # 重塑为 [num_tokens, hidden_size]
        attn_output = attn_output.reshape(num_tokens, self.hidden_size)

        # 通过 c_proj
        output = self.c_proj(attn_output)

        return output, None  # Paged Attention 不返回传统 KV cache
