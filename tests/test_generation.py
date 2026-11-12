"""测试采样策略与端到端生成（统一走 Engine）"""

import pytest
import torch

from minivllm.engine import Engine
from minivllm.sampler import Sampler
from minivllm.scheduler import SchedulerConfig
from minivllm.sequence import GenerationRequest, Sequence
from minivllm.tokenizer import TokenizerWrapper


@pytest.fixture(scope="module")
def tokenizer(qwen1_model_path):
    """加载 tokenizer 并在所有测试间共享"""
    return TokenizerWrapper(qwen1_model_path)


@pytest.fixture(scope="module")
def engine(qwen1_model, tokenizer):
    """创建 Engine：与 HTTP 服务走同一条调度 + 前向路径"""
    config = SchedulerConfig(
        eos_token_id=tokenizer.eos_token_id,
        max_num_seqs=4,
        max_model_len=2048,
        enable_paged_attention=True,
    )
    return Engine(qwen1_model, config, device="cuda", model_config=qwen1_model.config)


# ============================================================================
# Request 和 Sequence 基础测试
# ============================================================================


def test_generation_request_creation():
    """测试 GenerationRequest 创建"""
    request = GenerationRequest(
        prompt="Hello, world!",
        prompt_token_ids=torch.tensor([1, 2, 3]),
        max_tokens=50,
        temperature=0.7,
        top_p=0.9,
        top_k=50,
    )

    assert request.prompt == "Hello, world!"
    assert request.max_tokens == 50
    assert request.temperature == 0.7
    assert request.top_p == 0.9
    assert request.top_k == 50
    assert request.request_id is not None


def test_sequence_creation():
    """测试 Sequence 创建和基本操作"""
    prompt_ids = torch.tensor([1, 2, 3])
    sequence = Sequence(
        request=GenerationRequest(prompt="p", prompt_token_ids=prompt_ids, request_id="test-id")
    )

    assert sequence.request_id == "test-id"
    assert torch.equal(sequence.prompt_token_ids, prompt_ids)
    assert len(sequence.generated_token_ids) == 0
    assert sequence.num_generated_tokens == 0
    assert not sequence.finished

    # 测试 add_token
    sequence.add_token(4, -1.5)
    assert sequence.num_generated_tokens == 1
    assert sequence.generated_token_ids == [4]
    assert sequence.logprobs == [-1.5]

    # 测试 all_token_ids
    all_ids = sequence.all_token_ids
    assert torch.equal(all_ids, torch.tensor([1, 2, 3, 4]))

    # 测试 mark_finished
    sequence.mark_finished("max_tokens")
    assert sequence.finished
    assert sequence.finish_reason == "max_tokens"


# ============================================================================
# Sampler 测试
# ============================================================================


def test_greedy_sample():
    """测试贪婪采样"""
    logits = torch.tensor([1.0, 2.0, 3.0, 0.5])

    token_id = Sampler.greedy_sample(logits)
    assert token_id == 2  # 最大值的索引


def test_temperature_sample():
    """测试温度采样"""
    logits = torch.tensor([1.0, 2.0, 3.0, 0.5])

    # Temperature = 0 应该等价于 greedy
    token_id = Sampler.temperature_sample(logits, temperature=0.0)
    assert token_id == 2

    # 正常温度采样（有随机性，只检查结果在范围内）
    token_id = Sampler.temperature_sample(logits, temperature=1.0)
    assert 0 <= token_id < 4


def test_top_k_sample():
    """测试 Top-K 采样"""
    logits = torch.tensor([1.0, 2.0, 3.0, 0.5, -1.0])

    # Top-2 应该只从索引 1 和 2 中采样
    results = set()
    for _ in range(20):
        token_id = Sampler.top_k_sample(logits, k=2, temperature=1.0)
        results.add(token_id)

    # 应该只包含 top-2 的索引 (1, 2)
    assert results.issubset({1, 2})


def test_top_p_sample():
    """测试 Top-P 采样"""
    logits = torch.tensor([1.0, 2.0, 3.0, 0.5, -1.0])

    # p=1.0 应该从所有 token 中采样
    token_id = Sampler.top_p_sample(logits, p=1.0, temperature=1.0)
    assert 0 <= token_id < 5

    # 小的 p 值应该只从高概率 token 中采样
    token_id = Sampler.top_p_sample(logits, p=0.1, temperature=1.0)
    assert token_id == 2  # 最高概率的 token


# ============================================================================
# 端到端生成测试
# ============================================================================


@pytest.mark.slow
def test_greedy_generation(engine, tokenizer):
    """测试贪婪生成"""
    prompt = "Hello"
    prompt_ids = torch.tensor(tokenizer.encode(prompt))

    request = GenerationRequest(
        prompt=prompt,
        prompt_token_ids=prompt_ids,
        max_tokens=10,
        temperature=0.0,  # Greedy
    )

    # 生成
    sequence = engine.generate(request)

    # 验证
    assert sequence.finished
    assert sequence.num_generated_tokens == 10
    assert sequence.finish_reason == "max_tokens"
    assert len(sequence.logprobs) == 10

    # 解码
    generated_text = tokenizer.decode(sequence.generated_token_ids)
    print(f"\nPrompt: {prompt}")
    print(f"Generated: {generated_text}")
    print(f"Full text: {tokenizer.decode(sequence.all_token_ids.tolist())}")


@pytest.mark.slow
def test_temperature_sampling(engine, tokenizer):
    """测试温度采样"""
    prompt = "Once upon a time"
    prompt_ids = torch.tensor(tokenizer.encode(prompt))

    request = GenerationRequest(
        prompt=prompt, prompt_token_ids=prompt_ids, max_tokens=20, temperature=0.7
    )

    sequence = engine.generate(request)
    generated_text = tokenizer.decode(sequence.generated_token_ids)

    print(f"\nPrompt: {prompt}")
    print(f"Generated: {generated_text}")

    assert sequence.finished
    assert sequence.num_generated_tokens <= 20


@pytest.mark.slow
def test_top_k_sampling(engine, tokenizer):
    """测试 Top-K 采样"""
    prompt = "The weather today is"
    prompt_ids = torch.tensor(tokenizer.encode(prompt))

    request = GenerationRequest(
        prompt=prompt,
        prompt_token_ids=prompt_ids,
        max_tokens=15,
        temperature=0.8,
        top_k=50,
    )

    sequence = engine.generate(request)
    generated_text = tokenizer.decode(sequence.generated_token_ids)

    print(f"\nPrompt: {prompt}")
    print(f"Generated: {generated_text}")

    assert sequence.finished


@pytest.mark.slow
def test_top_p_sampling(engine, tokenizer):
    """测试 Top-P 采样"""
    prompt = "The capital of France is"
    prompt_ids = torch.tensor(tokenizer.encode(prompt))

    request = GenerationRequest(
        prompt=prompt,
        prompt_token_ids=prompt_ids,
        max_tokens=15,
        temperature=0.8,
        top_p=0.95,
    )

    sequence = engine.generate(request)
    generated_text = tokenizer.decode(sequence.generated_token_ids)

    print(f"\nPrompt: {prompt}")
    print(f"Generated: {generated_text}")

    assert sequence.finished


@pytest.mark.slow
def test_stop_token(engine, tokenizer):
    """测试停止 token"""
    prompt = "Hello"
    prompt_ids = torch.tensor(tokenizer.encode(prompt))

    request = GenerationRequest(
        prompt=prompt,
        prompt_token_ids=prompt_ids,
        max_tokens=100,
        temperature=0.0,
        stop_sequences=[[tokenizer.eos_token_id]],
    )

    sequence = engine.generate(request)

    assert sequence.finished
    # 可能是 stop_token 或 max_tokens
    assert sequence.finish_reason in ["stop_token", "max_tokens"]

    print(f"\nFinish reason: {sequence.finish_reason}")
    print(f"Generated {sequence.num_generated_tokens} tokens")


@pytest.mark.slow
def test_batch_generation(engine, tokenizer):
    """测试批量生成"""
    prompts = ["Hello", "Once upon a time", "The weather is"]

    requests = []
    for prompt in prompts:
        prompt_ids = torch.tensor(tokenizer.encode(prompt))
        request = GenerationRequest(
            prompt=prompt, prompt_token_ids=prompt_ids, max_tokens=10, temperature=0.0
        )
        requests.append(request)

    # 批量生成
    sequences = engine.generate_batch(requests)

    assert len(sequences) == 3
    for i, sequence in enumerate(sequences):
        assert sequence.finished
        generated_text = tokenizer.decode(sequence.generated_token_ids)
        print(f"\nPrompt {i + 1}: {prompts[i]}")
        print(f"Generated: {generated_text}")


@pytest.mark.slow
def test_logprobs_recording(engine, tokenizer):
    """测试 log 概率记录"""
    prompt = "Hello"
    prompt_ids = torch.tensor(tokenizer.encode(prompt))

    request = GenerationRequest(
        prompt=prompt, prompt_token_ids=prompt_ids, max_tokens=5, temperature=0.0
    )

    sequence = engine.generate(request)

    # 验证 logprobs
    assert len(sequence.logprobs) == 5
    for logprob in sequence.logprobs:
        assert isinstance(logprob, float)
        assert logprob <= 0.0  # log 概率应该 <= 0

    print(f"\nLogprobs: {sequence.logprobs}")


# ============================================================================
# KV Cache 测试
# ============================================================================


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
