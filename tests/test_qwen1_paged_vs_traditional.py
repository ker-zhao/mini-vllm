"""
End-to-End 对比测试：Qwen 模型使用 Paged Attention vs 传统 KV Cache

测试目标：
确保使用 Paged Attention 的 Qwen 模型与原始实现（传统 KV cache）产生完全等价的输出

对比方式：
- 版本 A: 传统 KV cache（PyTorch 原生实现）
- 版本 B: Paged Attention（Triton kernel）
- 验证：相同输入下，两个版本的输出完全一致
"""

import pytest
import torch
import torch.nn.functional as F

from minillm.attention.block_manager import BlockManager
from minillm.attention.paged_attention_triton import paged_attention_triton
from minillm.layers.rotary_embedding import RotaryEmbedding, apply_rotary_pos_emb

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available",
)


class TestQwenAttentionEquivalence:
    """测试 Qwen Attention 的两种实现等价性"""

    def _compute_traditional_attention(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        num_heads: int,
        head_dim: int,
        rotary_emb: RotaryEmbedding,
        c_attn_weight: torch.Tensor,
        c_attn_bias: torch.Tensor,
        c_proj_weight: torch.Tensor,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """传统 KV cache 的 attention 计算（模拟 QwenAttention._forward_traditional）"""
        batch_size, seq_length, hidden_size = hidden_states.shape
        scaling = head_dim**-0.5

        # 1. QKV 投影
        qkv = F.linear(hidden_states, c_attn_weight, c_attn_bias)
        q, k, v = qkv.split(hidden_size, dim=-1)

        # 2. Reshape
        q = q.view(batch_size, seq_length, num_heads, head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_length, num_heads, head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_length, num_heads, head_dim).transpose(1, 2)

        # 3. RoPE
        past_length = 0
        if past_key_value is not None:
            past_length = past_key_value[0].shape[2]

        position_ids = torch.arange(
            past_length, past_length + seq_length, dtype=torch.long, device=hidden_states.device
        )
        position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)
        cos, sin = rotary_emb(v, position_ids)
        q, k = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)

        # 4. 拼接 past KV
        if past_key_value is not None:
            past_k, past_v = past_key_value
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        new_past_key_value = (k, v)

        # 5. Attention 计算
        scores = torch.matmul(q, k.transpose(-2, -1)) * scaling
        scores = scores + attention_mask
        attn_weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        output = torch.matmul(attn_weights, v)

        # 6. Reshape 和投影
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_length, hidden_size)
        output = F.linear(output, c_proj_weight)

        return output, new_past_key_value

    def _compute_paged_attention(
        self,
        hidden_states: torch.Tensor,
        context_lens: torch.Tensor,
        cu_seqlens: torch.Tensor,
        block_tables: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        num_heads: int,
        head_dim: int,
        rotary_emb: RotaryEmbedding,
        c_attn_weight: torch.Tensor,
        c_attn_bias: torch.Tensor,
        c_proj_weight: torch.Tensor,
        block_size: int,
    ) -> torch.Tensor:
        """Paged Attention 的计算（模拟 QwenAttention._forward_paged_attention）"""
        num_tokens, hidden_size = hidden_states.shape
        batch_size = block_tables.shape[0]
        scaling = head_dim**-0.5

        # 1. QKV 投影
        qkv = F.linear(hidden_states, c_attn_weight, c_attn_bias)
        q, k, v = qkv.split(hidden_size, dim=-1)

        # 2. Reshape
        q = q.view(num_tokens, num_heads, head_dim)
        k = k.view(num_tokens, num_heads, head_dim)
        v = v.view(num_tokens, num_heads, head_dim)

        # 3. RoPE（简化版本，假设每个序列从 context_len 开始）
        # 为每个 token 计算 position
        position_ids_list = []
        token_idx = 0
        for i in range(batch_size):
            context_len = int(context_lens[i].item())
            seq_start = int(cu_seqlens[i].item())
            seq_end = int(cu_seqlens[i + 1].item())
            seq_len = seq_end - seq_start

            for j in range(seq_len):
                position_ids_list.append(context_len + j)
                token_idx += 1

        position_ids = torch.tensor(
            position_ids_list, dtype=torch.long, device=hidden_states.device
        )
        cos, sin = rotary_emb(v, position_ids.unsqueeze(0))

        # 应用 RoPE
        q_4d = q.unsqueeze(0).transpose(1, 2)
        k_4d = k.unsqueeze(0).transpose(1, 2)
        q_4d, k_4d = apply_rotary_pos_emb(q_4d, k_4d, cos, sin, unsqueeze_dim=1)
        q = q_4d.transpose(1, 2).squeeze(0)
        k = k_4d.transpose(1, 2).squeeze(0)

        # 4. Paged Attention 计算
        attn_output = paged_attention_triton(
            query=q,
            key=k,
            value=v,
            key_cache=key_cache,
            value_cache=value_cache,
            block_tables=block_tables,
            context_lens=context_lens,
            cu_seqlens=cu_seqlens,
            block_size=block_size,
            scale=scaling,
            num_kv_groups=1,
        )

        # 5. Reshape 和投影
        attn_output = attn_output.reshape(num_tokens, hidden_size)
        return F.linear(attn_output, c_proj_weight)

    def test_single_token_equivalence(self):
        """测试单个 token 的等价性"""
        device = torch.device("cuda")
        dtype = torch.float16

        # Qwen 配置
        batch_size = 1
        seq_len = 1
        num_heads = 16
        head_dim = 128
        hidden_size = num_heads * head_dim
        block_size = 16

        # 创建模拟的权重（使用更小的标准差避免 FP16 溢出）
        torch.manual_seed(42)
        std_scale = 0.02
        c_attn_weight = (
            torch.randn(hidden_size * 3, hidden_size, device=device, dtype=dtype) * std_scale
        )
        c_attn_bias = torch.randn(hidden_size * 3, device=device, dtype=dtype) * std_scale
        c_proj_weight = (
            torch.randn(hidden_size, hidden_size, device=device, dtype=dtype) * std_scale
        )
        rotary_emb = RotaryEmbedding(head_dim, max_position_embeddings=8192, base=10000).to(device)

        # 输入
        hidden_states = (
            torch.randn(batch_size, seq_len, hidden_size, device=device, dtype=dtype) * 0.1
        )

        # === 版本 A: 传统 KV cache ===
        attention_mask = torch.zeros(1, 1, seq_len, seq_len, device=device, dtype=dtype)
        output_traditional, past_kv = self._compute_traditional_attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            num_heads=num_heads,
            head_dim=head_dim,
            rotary_emb=rotary_emb,
            c_attn_weight=c_attn_weight,
            c_attn_bias=c_attn_bias,
            c_proj_weight=c_proj_weight,
            past_key_value=None,
        )

        # === 版本 B: Paged Attention ===
        # 创建 BlockManager
        block_manager = BlockManager(
            block_size=block_size,
            num_blocks=10,
            num_layers=1,
            num_kv_heads=num_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
            shuffle_blocks=False,
        )

        blocks = block_manager.allocate(1)
        block_tables = torch.tensor([blocks + [0] * 9], dtype=torch.int32, device=device)
        context_lens = torch.tensor([0], dtype=torch.int32, device=device)
        cu_seqlens = torch.tensor([0, seq_len], dtype=torch.int32, device=device)
        key_cache, value_cache = block_manager.get_physical_kv_cache(0)

        hidden_states_paged = hidden_states.view(seq_len, hidden_size)
        output_paged = self._compute_paged_attention(
            hidden_states=hidden_states_paged,
            context_lens=context_lens,
            cu_seqlens=cu_seqlens,
            block_tables=block_tables,
            key_cache=key_cache,
            value_cache=value_cache,
            num_heads=num_heads,
            head_dim=head_dim,
            rotary_emb=rotary_emb,
            c_attn_weight=c_attn_weight,
            c_attn_bias=c_attn_bias,
            c_proj_weight=c_proj_weight,
            block_size=block_size,
        )

        # === 验证等价性 ===
        output_paged = output_paged.view(batch_size, seq_len, hidden_size)
        torch.testing.assert_close(output_paged, output_traditional, rtol=1e-2, atol=1e-2)
        print("✓ Single token equivalence test passed")

    def test_prefill_equivalence(self):
        """测试 prefill 阶段的等价性"""
        device = torch.device("cuda")
        dtype = torch.float16

        batch_size = 1
        seq_len = 10
        num_heads = 8
        head_dim = 128
        hidden_size = num_heads * head_dim
        block_size = 16

        # 创建权重
        torch.manual_seed(42)
        std_scale = 0.02
        c_attn_weight = (
            torch.randn(hidden_size * 3, hidden_size, device=device, dtype=dtype) * std_scale
        )
        c_attn_bias = torch.randn(hidden_size * 3, device=device, dtype=dtype) * std_scale
        c_proj_weight = (
            torch.randn(hidden_size, hidden_size, device=device, dtype=dtype) * std_scale
        )
        rotary_emb = RotaryEmbedding(head_dim, max_position_embeddings=8192, base=10000).to(device)

        # 输入
        hidden_states = (
            torch.randn(batch_size, seq_len, hidden_size, device=device, dtype=dtype) * 0.1
        )

        # === 版本 A: 传统 KV cache ===
        # 构造 causal mask
        attention_mask = torch.zeros(1, 1, seq_len, seq_len, device=device, dtype=dtype)
        for i in range(seq_len):
            for j in range(seq_len):
                if j > i:
                    attention_mask[0, 0, i, j] = float("-inf")

        output_traditional, past_kv = self._compute_traditional_attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            num_heads=num_heads,
            head_dim=head_dim,
            rotary_emb=rotary_emb,
            c_attn_weight=c_attn_weight,
            c_attn_bias=c_attn_bias,
            c_proj_weight=c_proj_weight,
            past_key_value=None,
        )

        # === 版本 B: Paged Attention ===
        block_manager = BlockManager(
            block_size=block_size,
            num_blocks=10,
            num_layers=1,
            num_kv_heads=num_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
            shuffle_blocks=False,
        )

        blocks_needed = (seq_len + block_size - 1) // block_size
        blocks = block_manager.allocate(blocks_needed)
        block_tables = torch.tensor(
            [blocks + [0] * (10 - len(blocks))], dtype=torch.int32, device=device
        )
        context_lens = torch.tensor([0], dtype=torch.int32, device=device)
        cu_seqlens = torch.tensor([0, seq_len], dtype=torch.int32, device=device)
        key_cache, value_cache = block_manager.get_physical_kv_cache(0)

        hidden_states_paged = hidden_states.view(seq_len, hidden_size)
        output_paged = self._compute_paged_attention(
            hidden_states=hidden_states_paged,
            context_lens=context_lens,
            cu_seqlens=cu_seqlens,
            block_tables=block_tables,
            key_cache=key_cache,
            value_cache=value_cache,
            num_heads=num_heads,
            head_dim=head_dim,
            rotary_emb=rotary_emb,
            c_attn_weight=c_attn_weight,
            c_attn_bias=c_attn_bias,
            c_proj_weight=c_proj_weight,
            block_size=block_size,
        )

        # === 验证等价性 ===
        output_paged = output_paged.view(batch_size, seq_len, hidden_size)
        torch.testing.assert_close(output_paged, output_traditional, rtol=1e-2, atol=1e-2)
        print("✓ Prefill equivalence test passed")

    def test_prefill_then_decode_equivalence(self):
        """测试 prefill + decode 流程的等价性"""
        device = torch.device("cuda")
        dtype = torch.float16

        batch_size = 1
        prefill_len = 8
        num_heads = 8
        head_dim = 64
        hidden_size = num_heads * head_dim
        block_size = 16

        # 创建权重
        torch.manual_seed(42)
        c_attn_weight = torch.randn(hidden_size * 3, hidden_size, device=device, dtype=dtype)
        c_attn_bias = torch.randn(hidden_size * 3, device=device, dtype=dtype)
        c_proj_weight = torch.randn(hidden_size, hidden_size, device=device, dtype=dtype)
        rotary_emb = RotaryEmbedding(head_dim, max_position_embeddings=8192, base=10000).to(device)

        # === Phase 1: Prefill ===
        hidden_states_prefill = torch.randn(
            batch_size, prefill_len, hidden_size, device=device, dtype=dtype
        )

        # 版本 A: 传统
        attention_mask_prefill = torch.zeros(
            1, 1, prefill_len, prefill_len, device=device, dtype=dtype
        )
        for i in range(prefill_len):
            for j in range(prefill_len):
                if j > i:
                    attention_mask_prefill[0, 0, i, j] = float("-inf")

        output_trad_prefill, past_kv_trad = self._compute_traditional_attention(
            hidden_states=hidden_states_prefill,
            attention_mask=attention_mask_prefill,
            num_heads=num_heads,
            head_dim=head_dim,
            rotary_emb=rotary_emb,
            c_attn_weight=c_attn_weight,
            c_attn_bias=c_attn_bias,
            c_proj_weight=c_proj_weight,
            past_key_value=None,
        )

        # 版本 B: Paged
        block_manager = BlockManager(
            block_size=block_size,
            num_blocks=20,
            num_layers=1,
            num_kv_heads=num_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
            shuffle_blocks=False,
        )

        blocks_needed = (prefill_len + block_size - 1) // block_size
        blocks = block_manager.allocate(blocks_needed)
        block_tables = torch.tensor(
            [blocks + [0] * (10 - len(blocks))], dtype=torch.int32, device=device
        )
        key_cache, value_cache = block_manager.get_physical_kv_cache(0)

        context_lens_prefill = torch.tensor([0], dtype=torch.int32, device=device)
        cu_seqlens_prefill = torch.tensor([0, prefill_len], dtype=torch.int32, device=device)

        output_paged_prefill = self._compute_paged_attention(
            hidden_states=hidden_states_prefill.view(prefill_len, hidden_size),
            context_lens=context_lens_prefill,
            cu_seqlens=cu_seqlens_prefill,
            block_tables=block_tables,
            key_cache=key_cache,
            value_cache=value_cache,
            num_heads=num_heads,
            head_dim=head_dim,
            rotary_emb=rotary_emb,
            c_attn_weight=c_attn_weight,
            c_attn_bias=c_attn_bias,
            c_proj_weight=c_proj_weight,
            block_size=block_size,
        )

        # 验证 prefill 阶段
        output_paged_prefill = output_paged_prefill.view(batch_size, prefill_len, hidden_size)
        torch.testing.assert_close(output_paged_prefill, output_trad_prefill, rtol=1e-2, atol=1e-2)

        # === Phase 2: Decode ===
        hidden_states_decode = torch.randn(batch_size, 1, hidden_size, device=device, dtype=dtype)

        # 版本 A: 传统
        attention_mask_decode = torch.zeros(1, 1, 1, prefill_len + 1, device=device, dtype=dtype)
        output_trad_decode, past_kv_trad = self._compute_traditional_attention(
            hidden_states=hidden_states_decode,
            attention_mask=attention_mask_decode,
            num_heads=num_heads,
            head_dim=head_dim,
            rotary_emb=rotary_emb,
            c_attn_weight=c_attn_weight,
            c_attn_bias=c_attn_bias,
            c_proj_weight=c_proj_weight,
            past_key_value=past_kv_trad,
        )

        # 版本 B: Paged
        context_lens_decode = torch.tensor([prefill_len], dtype=torch.int32, device=device)
        cu_seqlens_decode = torch.tensor([0, 1], dtype=torch.int32, device=device)

        output_paged_decode = self._compute_paged_attention(
            hidden_states=hidden_states_decode.view(1, hidden_size),
            context_lens=context_lens_decode,
            cu_seqlens=cu_seqlens_decode,
            block_tables=block_tables,
            key_cache=key_cache,
            value_cache=value_cache,
            num_heads=num_heads,
            head_dim=head_dim,
            rotary_emb=rotary_emb,
            c_attn_weight=c_attn_weight,
            c_attn_bias=c_attn_bias,
            c_proj_weight=c_proj_weight,
            block_size=block_size,
        )

        # 验证 decode 阶段
        output_paged_decode = output_paged_decode.view(batch_size, 1, hidden_size)
        torch.testing.assert_close(output_paged_decode, output_trad_decode, rtol=1e-2, atol=1e-2)

        print("✓ Prefill then decode equivalence test passed")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
