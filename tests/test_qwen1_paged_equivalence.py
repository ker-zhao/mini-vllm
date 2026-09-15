"""
端到端测试：Qwen 模型 Paged Attention 与传统方法的等价性

测试目标：
1. 加载真实的 Qwen-1.8B 权重
2. 对比使用 Paged Attention 和传统 KV cache 的输出
3. 验证 Prefill、Decode 和完整生成流程的等价性
4. 确保生成的 token ID 和 logits 完全一致

注意：测试使用 Qwen 一代模型，而不是 Qwen3.5
"""

from pathlib import Path

import pytest
import torch

from minillm import load_model
from minillm.attention.block_manager import BlockManager

# Qwen 1.8B 模型路径
QWEN_PATH = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--Qwen--Qwen-1_8B"
    / "snapshots"
    / "fa6e214ccbbc6a55235c26ef406355b6bfdf5eed"
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not QWEN_PATH.exists(),
    reason="CUDA not available or Qwen model not found",
)


class TestQwenPagedAttentionEquivalence:
    """测试 Qwen 模型使用 Paged Attention 与传统方法的等价性"""

    @pytest.fixture(scope="class")
    def qwen_model(self):
        """加载 Qwen 模型（所有测试共享）"""
        model = load_model(str(QWEN_PATH), device="cuda")
        model.eval()
        yield model
        del model
        torch.cuda.empty_cache()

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
            dtype=model_dtype,  # 使用模型的 dtype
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
        # 对于单个序列：[0, seq_len]
        # 对于多个序列：[0, seq1_len, seq1_len+seq2_len, ...]
        cu_seqlens = torch.zeros(batch_size + 1, dtype=torch.int32, device="cuda")
        for i in range(batch_size):
            cu_seqlens[i + 1] = cu_seqlens[i] + seq_len

        # 将 input_ids 展平为 [num_tokens]
        input_ids_flat = input_ids.reshape(-1)

        return input_ids_flat, block_tables, context_lens, cu_seqlens, block_ids

    @pytest.mark.slow
    def test_prefill_equivalence(self, qwen_model):
        """测试 Prefill 阶段的等价性"""
        model = qwen_model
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
        num_layers = model.config.num_hidden_layers
        past_key_values_paged = [(key_cache, value_cache) for _ in range(num_layers)]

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

        # 检查数值（允许小的浮点误差）
        max_diff = (logits_traditional - logits_paged).abs().max().item()
        print(f"Max logits difference: {max_diff:.6f}")

        # 使用相对宽松的容差，因为 float32 和不同的计算路径会有精度差异
        assert torch.allclose(
            logits_traditional, logits_paged, atol=5e-2, rtol=5e-2
        ), f"Logits mismatch! Max diff: {max_diff}"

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
    def test_decode_equivalence(self, qwen_model):
        """测试 Decode 阶段的等价性"""
        model = qwen_model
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
        past_key_values_paged = [(key_cache, value_cache) for _ in range(num_layers)]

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

        max_diff = (logits_traditional - logits_paged).abs().max().item()
        print(f"Max logits difference (decode): {max_diff:.6f}")

        assert torch.allclose(
            logits_traditional, logits_paged, atol=5e-2, rtol=5e-2
        ), f"Decode logits mismatch! Max diff: {max_diff}"

        # 检查生成的 token ID
        next_token_traditional = logits_traditional[:, -1, :].argmax(dim=-1)
        next_token_paged = logits_paged[:, -1, :].argmax(dim=-1)
        assert torch.equal(next_token_traditional, next_token_paged)

        print("✓ Decode equivalence test passed")
        print(f"  Prefill length: {prefill_len}")
        print(f"  Decode token: {new_token.item()}")
        print(f"  Next token: {next_token_traditional.item()}")

    @pytest.mark.slow
    def test_autoregressive_generation_equivalence(self, qwen_model):
        """测试完整自回归生成的等价性"""
        model = qwen_model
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
        past_key_values_paged = [(key_cache, value_cache) for _ in range(num_layers)]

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
    def test_different_sequence_lengths(self, qwen_model):
        """测试不同序列长度的等价性"""
        model = qwen_model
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
            past_key_values_paged = [(key_cache, value_cache) for _ in range(num_layers)]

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
            max_diff = (logits_traditional - logits_paged).abs().max().item()

            assert torch.allclose(
                logits_traditional, logits_paged, atol=5e-2, rtol=5e-2
            ), f"Mismatch at seq_len={seq_len}, max_diff={max_diff}"

            # 检查 token
            next_token_traditional = logits_traditional[:, -1, :].argmax(dim=-1)
            next_token_paged = logits_paged[:, -1, :].argmax(dim=-1)
            assert torch.equal(next_token_traditional, next_token_paged)

            print(f"  ✓ seq_len={seq_len}: max_diff={max_diff:.6f}")

        print(f"\n✓ Tested {len(test_lengths)} different sequence lengths successfully")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
