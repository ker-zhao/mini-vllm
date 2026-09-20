"""
Qwen1 端到端集成测试：Triton 算子路径 vs torch 参考路径

验证 ``MINILLM_USE_TRITON_OPS`` 开关切换的两条路径产出一致的结果，
覆盖传统 KV cache 与 Paged Attention 两条 attention 路径。

注意：fp16 下两条路径的差异来自不同的舍入顺序（Triton kernel 全程用
fp32 中间结果），量级在 fp16 精度极限附近，因此比较用相对容差并额外
断言 argmax 一致。真正证明 kernel 正确性的是 fp32 下的逐位接近。
"""

import pytest
import torch

from minillm import load_model
from minillm.attention.block_manager import BlockManager
from minillm.tokenizer import TokenizerWrapper
from minillm.triton_ops.switch import set_triton_ops

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")

BLOCK_SIZE = 16
PROMPTS = ["Hello, how are you?", "The capital of France is", "def fibonacci(n):", "今天天气很好"]


@pytest.fixture
def triton_switch():
    """切换 Triton 算子开关，测试结束后恢复原状"""
    states = []

    def _set(enabled: bool | None):
        states.append(enabled)
        set_triton_ops(enabled)

    yield _set

    set_triton_ops(None)


def _paged_inputs(model, input_ids):
    """构造 Paged Attention 所需的输入"""
    config = model.config
    batch_size, seq_len = input_ids.shape
    head_dim = config.hidden_size // config.num_attention_heads
    num_blocks = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE

    manager = BlockManager(
        block_size=BLOCK_SIZE,
        num_blocks=num_blocks + 2,
        num_layers=config.num_hidden_layers,
        num_kv_heads=config.num_attention_heads,
        head_dim=head_dim,
        dtype=next(model.parameters()).dtype,
        device="cuda",
        shuffle_blocks=False,
    )
    manager.allocate(num_blocks)
    key_cache, value_cache = manager.get_all_kv_cache()
    past = [(key_cache[i], value_cache[i]) for i in range(config.num_hidden_layers)]

    block_tables = torch.tensor([list(range(num_blocks))], dtype=torch.int32, device="cuda").expand(
        batch_size, -1
    )
    context_lens = torch.zeros(batch_size, dtype=torch.int32, device="cuda")
    cu_seqlens = torch.zeros(batch_size + 1, dtype=torch.int32, device="cuda")
    for i in range(batch_size):
        cu_seqlens[i + 1] = cu_seqlens[i] + seq_len

    return past, block_tables, context_lens, cu_seqlens


def _assert_paths_agree(triton_logits, torch_logits, label: str):
    """两条路径应给出一致的预测；数值差异在 fp16 精度量级内"""
    assert triton_logits.shape == torch_logits.shape

    # token 级一致性（不受浮点误差影响的强断言）
    assert torch.equal(triton_logits.argmax(-1), torch_logits.argmax(-1)), f"{label}: argmax 不一致"

    diff = (triton_logits.float() - torch_logits.float()).abs()
    scale = torch_logits.float().abs().max().item()
    rel = diff.max().item() / max(scale, 1e-6)
    assert rel < 2e-2, f"{label}: 相对差异过大 {rel:.3e} (max={diff.max().item():.3e})"


@pytest.mark.slow
class TestTritonOpsEquivalence:
    """两条实现路径的端到端等价性"""

    def test_traditional_path(self, qwen1_model, qwen1_model_path, triton_switch):
        """传统 KV cache 路径"""
        tokenizer = TokenizerWrapper(qwen1_model_path)

        for text in PROMPTS:
            input_ids = torch.tensor([tokenizer.encode(text)], device="cuda")

            triton_switch(True)
            with torch.no_grad():
                triton_logits, _ = qwen1_model(input_ids)

            triton_switch(False)
            with torch.no_grad():
                torch_logits, _ = qwen1_model(input_ids)

            _assert_paths_agree(triton_logits, torch_logits, f"traditional {text!r}")

    def test_paged_path(self, qwen1_model, qwen1_model_path, triton_switch):
        """Paged Attention 路径"""
        tokenizer = TokenizerWrapper(qwen1_model_path)

        for text in PROMPTS:
            input_ids = torch.tensor([tokenizer.encode(text)], device="cuda")

            logits = {}
            for label, enabled in (("triton", True), ("torch", False)):
                triton_switch(enabled)
                past, block_tables, context_lens, cu_seqlens = _paged_inputs(qwen1_model, input_ids)
                with torch.no_grad():
                    out, _ = qwen1_model(
                        input_ids.reshape(-1),
                        attention_mask=None,
                        past_key_values=past,
                        use_cache=False,
                        block_tables=block_tables,
                        context_lens=context_lens,
                        cu_seqlens=cu_seqlens,
                    )
                logits[label] = out.reshape(1, input_ids.shape[1], -1)

            _assert_paths_agree(logits["triton"], logits["torch"], f"paged {text!r}")

    def test_greedy_generation_identical(self, qwen1_model, qwen1_model_path, triton_switch):
        """贪心生成 30 个 token，两条路径应逐 token 相同"""
        tokenizer = TokenizerWrapper(qwen1_model_path)
        eos_token_id = tokenizer.eos_token_id

        for text in PROMPTS:
            prompt_ids = tokenizer.encode(text)
            tokens = {}

            for label, enabled in (("triton", True), ("torch", False)):
                triton_switch(enabled)
                current = torch.tensor([prompt_ids], device="cuda")
                with torch.no_grad():
                    for _ in range(30):
                        logits, _ = qwen1_model(current)
                        next_token = logits[:, -1, :].argmax(-1, keepdim=True)
                        current = torch.cat([current, next_token], dim=1)
                        if int(next_token) == eos_token_id:
                            break
                tokens[label] = current[0, len(prompt_ids) :].tolist()

            assert tokens["triton"] == tokens["torch"], (
                f"{text!r} 生成不一致:\n"
                f"  triton: {tokens['triton']}\n"
                f"  torch : {tokens['torch']}"
            )


@pytest.mark.slow
class TestTritonOpsFp32Exactness:
    """
    fp32 下 Triton 算子应与 torch 参考实现逐位接近。

    这是 kernel 正确性的决定性验证：没有 fp16 的舍入噪声掩盖问题。
    """

    def test_fp32_matches_torch(self, qwen1_model_path, triton_switch):
        tokenizer = TokenizerWrapper(qwen1_model_path)

        triton_switch(False)
        model = load_model(qwen1_model_path, device="cuda", dtype=torch.float32)
        model.eval()

        try:
            for text in PROMPTS:
                input_ids = torch.tensor([tokenizer.encode(text)], device="cuda")

                triton_switch(True)
                with torch.no_grad():
                    triton_logits, _ = model(input_ids)

                triton_switch(False)
                with torch.no_grad():
                    torch_logits, _ = model(input_ids)

                diff = (triton_logits - torch_logits).abs()
                rel = diff.max().item() / max(torch_logits.abs().max().item(), 1e-6)

                assert rel < 1e-4, (
                    f"fp32 下 {text!r} 的相对差异过大: {rel:.3e} " f"(max={diff.max().item():.3e})"
                )
        finally:
            del model
            torch.cuda.empty_cache()
