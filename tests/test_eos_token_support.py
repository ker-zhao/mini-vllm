"""EOS 停止语义。

回归背景：`Qwen3_5ForCausalLM.generate()` 曾自带一套生成循环与 EOS 判断，
与 Scheduler 的停止逻辑重复。现在停止条件只在 `Sequence.should_stop()` 一处，
本文件改成直接用 Engine 验证同一组语义。
"""

import pytest
import torch

from minivllm.config import Qwen3_5Config
from minivllm.models.qwen3_5 import Qwen3_5ForCausalLM
from tests.helpers import generate_tokens


def create_small_config():
    """创建一个小型测试配置"""
    return Qwen3_5Config(
        vocab_size=1000,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=512,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
    )


def test_generate_without_eos_token():
    """不提供 eos_token_id 时生成完整长度"""
    config = create_small_config()
    model = Qwen3_5ForCausalLM(config)
    model.eval()

    max_new_tokens = 10
    input_ids = torch.randint(0, config.vocab_size, (1, 8))

    generated = generate_tokens(model, input_ids, max_new_tokens=max_new_tokens, eos_token_id=None)

    assert len(generated) == max_new_tokens


def test_generate_with_eos_token_stops_early():
    """遇到 EOS 时提前停止，且 EOS 本身留在结果里"""
    config = create_small_config()
    model = Qwen3_5ForCausalLM(config)
    model.eval()

    max_new_tokens = 20
    eos_token_id = 999
    input_ids = torch.randint(0, config.vocab_size - 1, (1, 8))

    generated = generate_tokens(
        model,
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=0.8,
        eos_token_id=eos_token_id,
    )

    assert len(generated) <= max_new_tokens
    if len(generated) < max_new_tokens:
        assert generated[-1] == eos_token_id


def test_generate_with_eos_token_first_position():
    """第一个生成的 token 就是 EOS 时立即停止"""
    config = create_small_config()
    model = Qwen3_5ForCausalLM(config)
    model.eval()

    eos_token_id = 0
    input_ids = torch.randint(1, config.vocab_size, (1, 8))

    # 让 lm_head 强烈倾向 token 0
    with torch.no_grad():
        model.lm_head.weight.fill_(-10.0)
        model.lm_head.weight[eos_token_id, :] = 10.0
        model.model.embed_tokens.weight.fill_(0.1)
        model.model.embed_tokens.weight[eos_token_id, :] = 1.0

    generated = generate_tokens(model, input_ids, max_new_tokens=20, eos_token_id=eos_token_id)

    assert generated == [eos_token_id]


def test_greedy_is_deterministic():
    """贪心解码可复现：同一输入两次生成结果相同"""
    config = create_small_config()
    model = Qwen3_5ForCausalLM(config)
    model.eval()

    input_ids = torch.randint(0, config.vocab_size, (1, 8))

    first = generate_tokens(model, input_ids, max_new_tokens=10)
    second = generate_tokens(model, input_ids, max_new_tokens=10)

    assert first == second


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
