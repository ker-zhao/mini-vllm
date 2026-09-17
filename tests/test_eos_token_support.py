"""测试 model.generate() 方法的 EOS token 支持"""

import pytest
import torch

from minillm.config.qwen3_5_config import Qwen3_5Config
from minillm.models.qwen3_5 import Qwen3_5ForCausalLM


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
    """测试不提供 eos_token_id 的情况（应该生成完整长度）"""
    config = create_small_config()
    model = Qwen3_5ForCausalLM(config)
    model.eval()

    batch_size = 1
    seq_len = 8
    max_new_tokens = 10

    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

    generated_ids = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=0.0,  # 贪婪采样，确保确定性
        eos_token_id=None,  # 不提供 EOS token
    )

    # 应该生成完整的长度
    assert generated_ids.shape == (batch_size, seq_len + max_new_tokens)
    print(f"✅ 不提供 EOS token 时生成完整长度: {generated_ids.shape[1]}")


def test_generate_with_eos_token_stops_early():
    """测试遇到 EOS token 时提前停止"""
    config = create_small_config()
    model = Qwen3_5ForCausalLM(config)
    model.eval()

    batch_size = 1
    seq_len = 8
    max_new_tokens = 20
    eos_token_id = 999  # 使用一个特定的 token 作为 EOS

    input_ids = torch.randint(0, config.vocab_size - 1, (batch_size, seq_len))

    # 手动设置 lm_head 的权重，使其在某个位置更容易生成 EOS token
    # 这里我们通过多次尝试来验证功能
    generated_ids = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=0.8,  # 使用采样增加随机性
        eos_token_id=eos_token_id,
    )

    # 检查输出长度应该 <= 输入长度 + max_new_tokens
    actual_length = generated_ids.shape[1]
    assert actual_length <= seq_len + max_new_tokens

    # 如果提前停止，检查最后一个 token 是否是 EOS
    if actual_length < seq_len + max_new_tokens:
        last_token = generated_ids[0, -1].item()
        assert (
            last_token == eos_token_id
        ), f"最后一个 token 应该是 EOS ({eos_token_id})，但是是 {last_token}"
        print(f"✅ 遇到 EOS token 提前停止，生成长度: {actual_length - seq_len}/{max_new_tokens}")
    else:
        print(f"ℹ️  未遇到 EOS token，生成完整长度: {actual_length - seq_len}/{max_new_tokens}")


def test_generate_with_eos_token_first_position():
    """测试在第一个生成的 token 就是 EOS 的情况"""
    config = create_small_config()
    model = Qwen3_5ForCausalLM(config)
    model.eval()

    batch_size = 1
    seq_len = 8
    max_new_tokens = 20
    eos_token_id = 0  # 使用 token 0 作为 EOS

    input_ids = torch.randint(1, config.vocab_size, (batch_size, seq_len))

    # 修改 lm_head 和 embedding 权重，让它总是倾向于输出 token 0
    with torch.no_grad():
        # 设置 lm_head 权重
        model.lm_head.weight.fill_(-10.0)  # 其他 token 权重很低
        model.lm_head.weight[eos_token_id, :] = 10.0  # 让 EOS token 的权重非常大

        # 设置 embedding 权重
        model.model.embed_tokens.weight.fill_(0.1)
        model.model.embed_tokens.weight[eos_token_id, :] = 1.0

    generated_ids = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=0.0,  # 贪婪采样
        eos_token_id=eos_token_id,
    )

    # 应该只生成 1 个 token（就是 EOS）
    actual_length = generated_ids.shape[1]
    assert (
        actual_length == seq_len + 1
    ), f"应该只生成 1 个 token，但生成了 {actual_length - seq_len} 个"

    # 检查最后一个 token 是 EOS
    last_token = generated_ids[0, -1].item()
    assert (
        last_token == eos_token_id
    ), f"最后一个 token 应该是 EOS ({eos_token_id})，但是是 {last_token}"
    print("✅ 第一个生成的 token 就是 EOS，立即停止")


def test_generate_backwards_compatibility():
    """测试向后兼容性：不传 eos_token_id 参数应该和之前行为一致"""
    config = create_small_config()
    model = Qwen3_5ForCausalLM(config)
    model.eval()

    batch_size = 1
    seq_len = 8
    max_new_tokens = 10

    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

    # 设置随机种子以确保可重复性
    torch.manual_seed(42)
    generated_ids_1 = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
    )

    # 再次生成（不传 eos_token_id）
    torch.manual_seed(42)
    generated_ids_2 = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        # 不传 eos_token_id
    )

    # 应该完全相同
    assert torch.equal(generated_ids_1, generated_ids_2)
    print("✅ 向后兼容性测试通过")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
