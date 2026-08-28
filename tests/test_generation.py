"""测试生成逻辑的端到端功能"""

from pathlib import Path

import pytest
import torch

from minillm import load_model
from minillm.generation import GenerationRequest, Generator, Sampler, Sequence
from minillm.tokenizer import TokenizerWrapper

# Qwen1 模型路径
QWEN1_PATH = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--Qwen--Qwen-1_8B"
    / "snapshots"
    / "fa6e214ccbbc6a55235c26ef406355b6bfdf5eed"
)


# 使用 pytest fixture 来共享模型实例
@pytest.fixture(scope="module")
def qwen_model():
    """加载 Qwen1 模型并在所有测试间共享"""
    if not QWEN1_PATH.exists():
        pytest.skip(f"Model not found at {QWEN1_PATH}")

    model = load_model(str(QWEN1_PATH), device="cuda")
    model.eval()
    yield model

    # 测试完成后释放内存
    del model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None


@pytest.fixture(scope="module")
def tokenizer():
    """加载 tokenizer 并在所有测试间共享"""
    if not QWEN1_PATH.exists():
        pytest.skip(f"Model not found at {QWEN1_PATH}")

    return TokenizerWrapper(str(QWEN1_PATH))


@pytest.fixture(scope="module")
def generator(qwen_model):
    """创建 Generator 实例"""
    return Generator(qwen_model, device="cuda")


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
    sequence = Sequence(request_id="test-id", prompt_token_ids=prompt_ids)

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
def test_greedy_generation(generator, tokenizer):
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
    sequence = generator.generate(request, verbose=True)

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
def test_temperature_sampling(generator, tokenizer):
    """测试温度采样"""
    prompt = "Once upon a time"
    prompt_ids = torch.tensor(tokenizer.encode(prompt))

    request = GenerationRequest(
        prompt=prompt, prompt_token_ids=prompt_ids, max_tokens=20, temperature=0.7
    )

    sequence = generator.generate(request)
    generated_text = tokenizer.decode(sequence.generated_token_ids)

    print(f"\nPrompt: {prompt}")
    print(f"Generated: {generated_text}")

    assert sequence.finished
    assert sequence.num_generated_tokens <= 20


@pytest.mark.slow
def test_top_k_sampling(generator, tokenizer):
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

    sequence = generator.generate(request)
    generated_text = tokenizer.decode(sequence.generated_token_ids)

    print(f"\nPrompt: {prompt}")
    print(f"Generated: {generated_text}")

    assert sequence.finished


@pytest.mark.slow
def test_top_p_sampling(generator, tokenizer):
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

    sequence = generator.generate(request)
    generated_text = tokenizer.decode(sequence.generated_token_ids)

    print(f"\nPrompt: {prompt}")
    print(f"Generated: {generated_text}")

    assert sequence.finished


@pytest.mark.slow
def test_stop_token(generator, tokenizer):
    """测试停止 token"""
    prompt = "Hello"
    prompt_ids = torch.tensor(tokenizer.encode(prompt))

    request = GenerationRequest(
        prompt=prompt,
        prompt_token_ids=prompt_ids,
        max_tokens=100,
        temperature=0.0,
        stop_tokens=[tokenizer.eos_token_id],
    )

    sequence = generator.generate(request)

    assert sequence.finished
    # 可能是 stop_token 或 max_tokens
    assert sequence.finish_reason in ["stop_token", "max_tokens"]

    print(f"\nFinish reason: {sequence.finish_reason}")
    print(f"Generated {sequence.num_generated_tokens} tokens")


@pytest.mark.slow
def test_batch_generation(generator, tokenizer):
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
    sequences = generator.generate_batch(requests, verbose=False)

    assert len(sequences) == 3
    for i, sequence in enumerate(sequences):
        assert sequence.finished
        generated_text = tokenizer.decode(sequence.generated_token_ids)
        print(f"\nPrompt {i + 1}: {prompts[i]}")
        print(f"Generated: {generated_text}")


@pytest.mark.slow
def test_logprobs_recording(generator, tokenizer):
    """测试 log 概率记录"""
    prompt = "Hello"
    prompt_ids = torch.tensor(tokenizer.encode(prompt))

    request = GenerationRequest(
        prompt=prompt, prompt_token_ids=prompt_ids, max_tokens=5, temperature=0.0
    )

    sequence = generator.generate(request)

    # 验证 logprobs
    assert len(sequence.logprobs) == 5
    for logprob in sequence.logprobs:
        assert isinstance(logprob, float)
        assert logprob <= 0.0  # log 概率应该 <= 0

    print(f"\nLogprobs: {sequence.logprobs}")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
