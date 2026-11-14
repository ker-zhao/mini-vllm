import torch
import torch.nn as nn

from minivllm.attention import paged_attention
from minivllm.config import ModelConfig
from minivllm.distributed.switch import tp_size
from minivllm.distributed.tp_layers import QKVParallelLinear, RowParallelLinear
from minivllm.layers.rotary_embedding import RotaryEmbedding, apply_rotary_pos_emb
from minivllm.triton_ops import apply_rope
from minivllm.triton_ops.switch import use_triton_ops


def build_paged_position_ids(
    cu_seqlens: torch.Tensor, context_lens: torch.Tensor, num_tokens: int
) -> torch.Tensor:
    """构造 paged batch 中每个 token 的绝对位置。

    每个 token 的位置 = 所属序列写入前的 context_len + 它在序列内的偏移。
    ``output_size=num_tokens`` 很关键：不传时 ``repeat_interleave`` 会先对
    repeats 求和并触发一次 GPU→CPU 同步。
    """
    seq_lens = (cu_seqlens[1:] - cu_seqlens[:-1]).long()
    token_seq_starts = torch.repeat_interleave(
        cu_seqlens[:-1].long(), seq_lens, output_size=num_tokens
    )
    token_context_lens = torch.repeat_interleave(
        context_lens.long(), seq_lens, output_size=num_tokens
    )
    return token_context_lens + (
        torch.arange(num_tokens, device=cu_seqlens.device) - token_seq_starts
    )


class QwenAttention(nn.Module):
    """
    Qwen 的多头注意力机制 (MHA)

    特点：
    1. 使用标准 MHA（不是 GQA）
    2. 使用 c_attn（合并的 QKV 投影）
    3. 应用 RoPE 位置编码

    张量并行：
    - Q/K/V 按 **head** 切分（rank r 持有第 [r*H/tp, (r+1)*H/tp) 个 head），
      每个 head 的 head_dim 保持完整，因此 RoPE 表无需改动
    - c_proj 按输入维切分，all-reduce 在层内完成
    - 只要各 rank 的 Q head 与 KV head 都是连续同序划分，
      PagedAttention 的 kernel 能从张量形状自行推出 head 数，无需额外映射
    """

    def __init__(self, config: ModelConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        # 本地 head 数：head_dim 不切分，切的是 head 的数量
        self.num_heads = config.num_attention_heads // tp_size()
        self.head_dim = self.hidden_size // config.num_attention_heads
        self.hidden_size_per_partition = self.num_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        # Qwen 的注意力层使用 c_attn（合并的 QKV）。Q/K/V 三段分别按 head 切分，
        # 不能做整体连续切片；c_proj 的 all-reduce 在层内完成。
        self.c_attn = QKVParallelLinear(
            config.hidden_size,
            q_features=config.hidden_size,
            kv_features=config.hidden_size,
            bias=True,
        )
        self.c_proj = RowParallelLinear(config.hidden_size, config.hidden_size, bias=False)

        # RoPE
        self.rotary_emb = RotaryEmbedding(
            self.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_theta,
        )

    def _apply_rope(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        validate_range: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        施加 RoPE

        Args:
            q: [batch, heads, seq, dim] 或 [num_tokens, heads, dim]
            k: 同 q
            position_ids: [batch, seq] 或 [num_tokens]

        Returns:
            (q, k)：Triton 路径下为原地修改后的同一批张量
        """
        if use_triton_ops():
            return apply_rope(
                q,
                k,
                self.rotary_emb.cos_cached,
                self.rotary_emb.sin_cached,
                position_ids,
                validate_range=validate_range,
            )

        # torch 回退：非 4 维布局需先转成 apply_rotary_pos_emb 期望的
        # [batch, heads, seq, dim]（仅是 view，不产生拷贝）
        if q.ndim == 4:
            cos, sin = self.rotary_emb(q, position_ids)
            return apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)

        q_4d = q.unsqueeze(0).transpose(1, 2)
        k_4d = k.unsqueeze(0).transpose(1, 2)
        cos, sin = self.rotary_emb(q, position_ids.unsqueeze(0))
        q_4d, k_4d = apply_rotary_pos_emb(q_4d, k_4d, cos, sin, unsqueeze_dim=1)
        return q_4d.transpose(1, 2).squeeze(0), k_4d.transpose(1, 2).squeeze(0)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        block_tables: torch.Tensor | None = None,
        context_lens: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        key_cache: torch.Tensor | None = None,
        value_cache: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        decode_query_count: int | None = None,
        max_prefill_query_len: int | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """
        Args:
            hidden_states: [batch, seq_len, hidden_size] 或 [num_tokens, hidden_size] (paged attention)
            attention_mask: [1, 1, query_len, key_len] 或 None
            past_key_value: (key_cache, value_cache) 或 None (传统方式)
            use_cache: 是否返回 KV cache
            block_tables: [batch_size, max_num_blocks] (paged attention)
            context_lens: [batch_size] (paged attention)
            cu_seqlens: [batch_size + 1] (paged attention, cumulative sequence lengths)
            key_cache: [num_blocks, block_size, num_kv_heads, head_dim] (paged attention)
            value_cache: [num_blocks, block_size, num_kv_heads, head_dim] (paged attention)
                Qwen 是 MHA，num_kv_heads == num_heads；张量并行下两者都是
                **本 rank 的** head 数

        Returns:
            (output, new_past_key_value):
                output: [batch, seq_len, hidden_size] 或 [num_tokens, hidden_size]
                new_past_key_value: (key, value) 如果 use_cache=True (传统方式)
        """
        # 检测是否使用 Paged Attention
        if (
            block_tables is not None
            and context_lens is not None
            and cu_seqlens is not None
            and key_cache is not None
            and value_cache is not None
        ):
            return self._forward_paged_attention(
                hidden_states,
                block_tables,
                context_lens,
                cu_seqlens,
                key_cache,
                value_cache,
                position_ids,
                decode_query_count,
                max_prefill_query_len,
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
        qkv = self.c_attn(hidden_states)  # [batch, seq, 3*hidden_size_per_partition]

        # 2. 拆分为 Q, K, V（按本 rank 的宽度切）
        q, k, v = qkv.split(self.hidden_size_per_partition, dim=-1)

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

        # 应用 RoPE
        q, k = self._apply_rope(q, k, position_ids)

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
        output = output.view(batch_size, seq_length, self.hidden_size_per_partition)

        # 12. 通过 c_proj（行并行，层内已 all-reduce 回完整 hidden_size）
        output = self.c_proj(output)

        return output, new_past_key_value

    def _forward_paged_attention(
        self,
        hidden_states: torch.Tensor,
        block_tables: torch.Tensor,
        context_lens: torch.Tensor,
        cu_seqlens: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        decode_query_count: int | None = None,
        max_prefill_query_len: int | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """Paged Attention 的 forward 实现"""
        num_tokens = hidden_states.shape[0]

        # 1. 获取 QKV (合并的)
        qkv = self.c_attn(hidden_states)  # [num_tokens, 3*hidden_size_per_partition]

        # 2. 拆分为 Q, K, V（按本 rank 的宽度切）
        q, k, v = qkv.split(self.hidden_size_per_partition, dim=-1)

        # 3. Reshape 为 multi-head 格式（本 rank 只持有部分 head）
        q = q.view(num_tokens, self.num_heads, self.head_dim)
        k = k.view(num_tokens, self.num_heads, self.head_dim)
        v = v.view(num_tokens, self.num_heads, self.head_dim)

        # 4. 应用 RoPE
        # 每个 token 的绝对位置 = 所属序列的 context_len + 该 token 在序列内的偏移。
        # 正常情况下由模型 forward 每步算一次并传入；这里保留回退路径，便于
        # 单独测试 attention 层。
        if position_ids is None:
            position_ids = build_paged_position_ids(cu_seqlens, context_lens, num_tokens)

        # 位置范围由 Engine 的 max_model_len 检查保证，避免每层一次 GPU 同步。
        query_states, key_states = self._apply_rope(q, k, position_ids, validate_range=False)
        value_states = v  # [num_tokens, num_heads, head_dim]

        # 使用 Paged Attention 计算
        # 注意：key_cache 和 value_cache 已经是当前层的缓存
        # 不需要再次索引 [self.layer_idx]
        attn_output = paged_attention(
            query=query_states,
            key=key_states,
            value=value_states,
            key_cache=key_cache,  # 已经是当前层的，不需要再索引
            value_cache=value_cache,  # 已经是当前层的，不需要再索引
            block_tables=block_tables,
            context_lens=context_lens,
            cu_seqlens=cu_seqlens,
            block_size=key_cache.shape[1],  # 修改为 shape[1]（block_size）
            scale=self.scaling,
            decode_query_count=decode_query_count,
            max_prefill_query_len=max_prefill_query_len,
        )  # [num_tokens, num_heads, head_dim]

        # 重塑为 [num_tokens, hidden_size_per_partition]
        attn_output = attn_output.reshape(num_tokens, self.hidden_size_per_partition)

        # 通过 c_proj（行并行，层内已 all-reduce 回完整 hidden_size）
        output = self.c_proj(attn_output)

        return output, None  # Paged Attention 不返回传统 KV cache
