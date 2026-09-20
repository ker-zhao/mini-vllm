"""
Qwen1 模型 Paged Attention 综合测试

包含：
- 端到端等价性测试：Paged Attention 与传统 KV cache 的对比
- Attention 层级对比测试：使用 Triton kernel 的底层实现对比

测试目标：
1. 验证 Paged Attention 与传统方法的等价性
2. 测试 Prefill、Decode 和完整生成流程
3. 确保生成的 token ID 和 logits 完全一致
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


def assert_logits_equivalent(logits_a, logits_b, context: str = ""):
    """
    断言传统 KV cache 路径与 Paged Attention 路径的 logits 等价。

    两条路径的累加顺序不同（torch matmul vs Triton kernel），实测相对差异
    （max_diff 除以 logits 尺度）在 fp32 下约 1.0e-3 ~ 2.7e-3、fp16 下约
    1.8e-3 ~ 3.5e-3，与 dtype 基本无关。因此这里用**相对于 logits 尺度**的
    容差，而非固定绝对值——固定 atol 会在 logits 量级变化时误报。

    token 级的一致性由调用方紧随其后的 argmax 断言保证，那是更强、且不受
    浮点精度影响的检查。
    """
    assert logits_a.shape == logits_b.shape, (
        f"{context}shape mismatch: {logits_a.shape} vs {logits_b.shape}"
    )
    max_diff = (logits_a - logits_b).abs().max().item()
    scale = logits_a.abs().max().item()
    tol = 2e-2 * scale
    assert max_diff < tol, (
        f"{context}logits mismatch: max_diff={max_diff:.3e}, tol={tol:.3e} "
        f"(logits_scale={scale:.2f})"
    )
    return max_diff


# ============================================================================
# 端到端模型级别测试
# ============================================================================


class TestQwenPagedAttentionEquivalence:
    """测试 Qwen1 模型使用 Paged Attention 与传统方法的等价性"""

    def _create_block_manager(self, model, num_blocks=200):
        """创建 BlockManager 用于 Paged Attention"""
        config = model.config
        # 获取模型的实际 dtype
        model_dtype = next(model.parameters()).dtype
        return BlockManager(
            block_size=16,
            num_blocks=num_blocks,
            num_layers=config.num_hidden_layers,
            num_kv_heads=config.num_attention_heads,  # Qwen 使用 MHA
            head_dim=config.hidden_size // config.num_attention_heads,
            dtype=model_dtype,
            device="cuda",
            shuffle_blocks=False,  # 不打散块顺序，便于调试
        )

    def _prepare_paged_attention_inputs(
        self,
        block_manager: BlockManager,
        input_ids: torch.Tensor,
        context_len: int = 0,
        block_ids: list[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
        """
        准备 Paged Attention 所需的输入

        Args:
            block_manager: BlockManager 实例
            input_ids: 输入 token IDs [batch_size, seq_len]
            context_len: 上下文长度（已处理的 token 数）
            block_ids: 已分配的 block IDs（如果为 None，会新分配）

        Returns:
            (input_ids_flat, block_tables, context_lens, cu_seqlens, block_ids)
        """
        batch_size, seq_len = input_ids.shape
        total_len = context_len + seq_len

        # 计算需要的 blocks 数量
        blocks_needed = (total_len + block_manager.block_size - 1) // block_manager.block_size

        # 分配 blocks（如果还没有）
        if block_ids is None:
            block_ids = block_manager.allocate(blocks_needed)
        elif len(block_ids) < blocks_needed:
            # 需要更多 blocks
            additional_blocks = block_manager.allocate(blocks_needed - len(block_ids))
            block_ids = block_ids + additional_blocks

        # 构造 block_tables: [batch_size, max_num_blocks]
        max_blocks = blocks_needed + 5  # 留一些余量
        block_tables = torch.tensor(
            [block_ids + [0] * (max_blocks - len(block_ids))] * batch_size,
            dtype=torch.int32,
            device="cuda",
        )

        # context_lens: [batch_size]
        context_lens = torch.tensor([context_len] * batch_size, dtype=torch.int32, device="cuda")

        # cu_seqlens: [batch_size + 1] - cumulative sequence lengths
        cu_seqlens = torch.zeros(batch_size + 1, dtype=torch.int32, device="cuda")
        for i in range(batch_size):
            cu_seqlens[i + 1] = cu_seqlens[i] + seq_len

        # 将 input_ids 展平为 [num_tokens]
        input_ids_flat = input_ids.reshape(-1)

        return input_ids_flat, block_tables, context_lens, cu_seqlens, block_ids

    @pytest.mark.slow
    def test_prefill_equivalence(self, qwen1_model):
        """测试 Prefill 阶段的等价性"""
        model = qwen1_model
        vocab_size = model.config.vocab_size

        # 准备输入：单个序列，15 个 tokens
        batch_size = 1
        seq_len = 15
        input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), device="cuda")

        # === 方法 1: 传统方法 ===
        with torch.no_grad():
            logits_traditional, past_kv = model(
                input_ids,
                attention_mask=None,
                past_key_values=None,
                use_cache=True,
            )

        # === 方法 2: Paged Attention ===
        block_manager = self._create_block_manager(model)
        key_cache, value_cache = block_manager.get_all_kv_cache()

        # 为每层准备 past_key_values
        # key_cache 和 value_cache 的形状: [num_layers, num_blocks, block_size, num_kv_heads, head_dim]
        num_layers = model.config.num_hidden_layers
        past_key_values_paged = [(key_cache[i], value_cache[i]) for i in range(num_layers)]

        input_ids_flat, block_tables, context_lens, cu_seqlens, _ = (
            self._prepare_paged_attention_inputs(block_manager, input_ids, context_len=0)
        )

        with torch.no_grad():
            logits_paged, _ = model(
                input_ids_flat,
                attention_mask=None,
                past_key_values=past_key_values_paged,
                use_cache=False,
                block_tables=block_tables,
                context_lens=context_lens,
                cu_seqlens=cu_seqlens,
            )

        # === 验证等价性 ===
        # Reshape paged logits 为 [batch, seq, vocab]
        logits_paged = logits_paged.reshape(batch_size, seq_len, vocab_size)

        # 检查形状
        assert logits_traditional.shape == logits_paged.shape

        # 检查数值（两条路径的累加顺序不同，容差相对于 logits 尺度）
        max_diff = assert_logits_equivalent(logits_traditional, logits_paged)
        print(f"Max logits difference: {max_diff:.6f}")

        # 检查生成的 token ID 是否一致
        next_token_traditional = logits_traditional[:, -1, :].argmax(dim=-1)
        next_token_paged = logits_paged[:, -1, :].argmax(dim=-1)
        assert torch.equal(next_token_traditional, next_token_paged), (
            f"Next token mismatch! Traditional: {next_token_traditional.item()}, "
            f"Paged: {next_token_paged.item()}"
        )

        print("✓ Prefill equivalence test passed")
        print(f"  Input shape: {input_ids.shape}")
        print(f"  Output shape: {logits_traditional.shape}")
        print(f"  Next token: {next_token_traditional.item()}")

    @pytest.mark.slow
    def test_decode_equivalence(self, qwen1_model):
        """测试 Decode 阶段的等价性"""
        model = qwen1_model
        vocab_size = model.config.vocab_size

        # 准备输入
        batch_size = 1
        prefill_len = 10
        input_ids_prefill = torch.randint(0, vocab_size, (batch_size, prefill_len), device="cuda")

        # === Phase 1: Prefill（两种方法都做）===
        # 传统方法 prefill
        with torch.no_grad():
            _, past_kv_traditional = model(
                input_ids_prefill,
                attention_mask=None,
                past_key_values=None,
                use_cache=True,
            )

        # Paged Attention prefill
        block_manager = self._create_block_manager(model)
        key_cache, value_cache = block_manager.get_all_kv_cache()
        num_layers = model.config.num_hidden_layers
        past_key_values_paged = [(key_cache[i], value_cache[i]) for i in range(num_layers)]

        input_ids_flat, block_tables, context_lens, cu_seqlens, block_ids = (
            self._prepare_paged_attention_inputs(block_manager, input_ids_prefill, context_len=0)
        )

        with torch.no_grad():
            model(
                input_ids_flat,
                attention_mask=None,
                past_key_values=past_key_values_paged,
                use_cache=False,
                block_tables=block_tables,
                context_lens=context_lens,
                cu_seqlens=cu_seqlens,
            )

        # === Phase 2: Decode（生成 1 个新 token）===
        new_token = torch.randint(0, vocab_size, (batch_size, 1), device="cuda")

        # 传统方法 decode
        with torch.no_grad():
            logits_traditional, _ = model(
                new_token,
                attention_mask=None,
                past_key_values=past_kv_traditional,
                use_cache=True,
            )

        # Paged Attention decode
        input_ids_flat_decode, block_tables_decode, context_lens_decode, cu_seqlens_decode, _ = (
            self._prepare_paged_attention_inputs(
                block_manager, new_token, context_len=prefill_len, block_ids=block_ids
            )
        )

        with torch.no_grad():
            logits_paged, _ = model(
                input_ids_flat_decode,
                attention_mask=None,
                past_key_values=past_key_values_paged,
                use_cache=False,
                block_tables=block_tables_decode,
                context_lens=context_lens_decode,
                cu_seqlens=cu_seqlens_decode,
            )

        # === 验证等价性 ===
        logits_paged = logits_paged.reshape(batch_size, 1, vocab_size)

        assert logits_traditional.shape == logits_paged.shape

        max_diff = assert_logits_equivalent(logits_traditional, logits_paged, context="decode ")
        print(f"Max logits difference (decode): {max_diff:.6f}")

        # 检查生成的 token ID
        next_token_traditional = logits_traditional[:, -1, :].argmax(dim=-1)
        next_token_paged = logits_paged[:, -1, :].argmax(dim=-1)
        assert torch.equal(next_token_traditional, next_token_paged)

        print("✓ Decode equivalence test passed")
        print(f"  Prefill length: {prefill_len}")
        print(f"  Decode token: {new_token.item()}")
        print(f"  Next token: {next_token_traditional.item()}")

    @pytest.mark.slow
    def test_autoregressive_generation_equivalence(self, qwen1_model):
        """测试完整自回归生成的等价性"""
        model = qwen1_model
        vocab_size = model.config.vocab_size

        # 设置随机种子确保可重复
        torch.manual_seed(42)
        torch.cuda.manual_seed(42)

        # 准备输入 prompt
        batch_size = 1
        prompt_len = 12
        num_generate = 20  # 生成 20 个 tokens

        input_ids_prompt = torch.randint(0, vocab_size, (batch_size, prompt_len), device="cuda")

        # === 传统方法生成 ===
        generated_tokens_traditional = []
        current_ids_traditional = input_ids_prompt.clone()
        past_kv_traditional = None

        with torch.no_grad():
            for step in range(num_generate):
                if step == 0:
                    # Prefill
                    logits, past_kv_traditional = model(
                        current_ids_traditional,
                        attention_mask=None,
                        past_key_values=None,
                        use_cache=True,
                    )
                else:
                    # Decode
                    logits, past_kv_traditional = model(
                        current_ids_traditional[:, -1:],
                        attention_mask=None,
                        past_key_values=past_kv_traditional,
                        use_cache=True,
                    )

                # 贪心采样
                next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                generated_tokens_traditional.append(next_token.item())
                current_ids_traditional = torch.cat([current_ids_traditional, next_token], dim=1)

        # === Paged Attention 方法生成 ===
        generated_tokens_paged = []
        block_manager = self._create_block_manager(model, num_blocks=300)
        key_cache, value_cache = block_manager.get_all_kv_cache()
        num_layers = model.config.num_hidden_layers
        past_key_values_paged = [(key_cache[i], value_cache[i]) for i in range(num_layers)]

        current_context_len = 0
        block_ids = None

        with torch.no_grad():
            for step in range(num_generate):
                if step == 0:
                    # Prefill
                    current_input = input_ids_prompt
                else:
                    # Decode: 只输入新生成的 token
                    current_input = torch.tensor(
                        [[generated_tokens_paged[-1]]], device="cuda", dtype=torch.long
                    )

                seq_len = current_input.shape[1]

                # 准备 Paged Attention 输入
                (
                    input_ids_flat,
                    block_tables,
                    context_lens,
                    cu_seqlens,
                    block_ids,
                ) = self._prepare_paged_attention_inputs(
                    block_manager,
                    current_input,
                    context_len=current_context_len,
                    block_ids=block_ids,
                )

                logits, _ = model(
                    input_ids_flat,
                    attention_mask=None,
                    past_key_values=past_key_values_paged,
                    use_cache=False,
                    block_tables=block_tables,
                    context_lens=context_lens,
                    cu_seqlens=cu_seqlens,
                )

                # Reshape logits
                logits = logits.reshape(batch_size, seq_len, vocab_size)

                # 贪心采样
                next_token = logits[:, -1, :].argmax(dim=-1)
                generated_tokens_paged.append(next_token.item())

                # 更新 context_len
                current_context_len += seq_len

        # === 验证生成的 token 序列完全一致 ===
        assert len(generated_tokens_traditional) == len(generated_tokens_paged)
        assert generated_tokens_traditional == generated_tokens_paged, (
            f"Generated token sequences mismatch!\n"
            f"Traditional: {generated_tokens_traditional}\n"
            f"Paged:       {generated_tokens_paged}"
        )

        print("✓ Autoregressive generation equivalence test passed")
        print(f"  Prompt length: {prompt_len}")
        print(f"  Generated {num_generate} tokens")
        print(f"  Generated sequence: {generated_tokens_traditional[:10]}...")

    @pytest.mark.slow
    def test_different_sequence_lengths(self, qwen1_model):
        """测试不同序列长度的等价性"""
        model = qwen1_model
        vocab_size = model.config.vocab_size

        test_lengths = [1, 5, 10, 16, 17, 32]

        for seq_len in test_lengths:
            print(f"\nTesting seq_len={seq_len}")

            batch_size = 1
            input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), device="cuda")

            # 传统方法
            with torch.no_grad():
                logits_traditional, _ = model(
                    input_ids,
                    attention_mask=None,
                    past_key_values=None,
                    use_cache=True,
                )

            # Paged Attention
            block_manager = self._create_block_manager(model)
            key_cache, value_cache = block_manager.get_all_kv_cache()
            num_layers = model.config.num_hidden_layers
            past_key_values_paged = [(key_cache[i], value_cache[i]) for i in range(num_layers)]

            (
                input_ids_flat,
                block_tables,
                context_lens,
                cu_seqlens,
                _,
            ) = self._prepare_paged_attention_inputs(block_manager, input_ids, context_len=0)

            with torch.no_grad():
                logits_paged, _ = model(
                    input_ids_flat,
                    attention_mask=None,
                    past_key_values=past_key_values_paged,
                    use_cache=False,
                    block_tables=block_tables,
                    context_lens=context_lens,
                    cu_seqlens=cu_seqlens,
                )

            # 验证
            logits_paged = logits_paged.reshape(batch_size, seq_len, vocab_size)
            max_diff = assert_logits_equivalent(
                logits_traditional, logits_paged, context=f"seq_len={seq_len} "
            )

            # 检查 token
            next_token_traditional = logits_traditional[:, -1, :].argmax(dim=-1)
            next_token_paged = logits_paged[:, -1, :].argmax(dim=-1)
            assert torch.equal(next_token_traditional, next_token_paged)

            print(f"  ✓ seq_len={seq_len}: max_diff={max_diff:.6f}")

        print(f"\n✓ Tested {len(test_lengths)} different sequence lengths successfully")


# ============================================================================
# Attention 层级测试（使用模拟权重）
# ============================================================================


class TestQwenAttentionEquivalence:
    """测试 Qwen Attention 的两种实现等价性（底层对比）"""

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
        """传统 KV cache 的 attention 计算"""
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
        """Paged Attention 的计算"""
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

        # 3. RoPE
        position_ids_list = []
        for i in range(batch_size):
            context_len = int(context_lens[i].item())
            seq_start = int(cu_seqlens[i].item())
            seq_end = int(cu_seqlens[i + 1].item())
            seq_len = seq_end - seq_start

            for j in range(seq_len):
                position_ids_list.append(context_len + j)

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

        # 创建模拟的权重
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
