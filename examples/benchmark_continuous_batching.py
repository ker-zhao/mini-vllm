"""
性能基准测试：对比传统串行生成 vs Continuous Batching

测试场景：
1. 串行处理多个请求（使用 Generator）
2. 批量处理多个请求（使用 Engine + Continuous Batching）
"""

import time
from pathlib import Path

import torch

from minillm import Engine, Generator, SchedulerConfig, load_model
from minillm.generation import GenerationRequest
from minillm.tokenizer import TokenizerWrapper


def benchmark_serial_generation(generator, tokenizer, prompts, max_tokens):
    """串行生成基准测试"""
    print("\n" + "=" * 70)
    print("基准测试 1: 串行生成（传统方式）")
    print("=" * 70)

    start = time.time()
    sequences = []

    for _i, prompt in enumerate(prompts):
        prompt_ids = torch.tensor(tokenizer.encode(prompt))
        request = GenerationRequest(
            prompt=prompt,
            prompt_token_ids=prompt_ids,
            max_tokens=max_tokens,
            temperature=0.0,  # 确定性生成
        )

        sequence = generator.generate(request, use_cache=True, verbose=False)
        sequences.append(sequence)

    elapsed = time.time() - start

    total_tokens = sum(seq.num_generated_tokens for seq in sequences)

    print(f"处理请求数: {len(prompts)}")
    print(f"总生成 tokens: {total_tokens}")
    print(f"总耗时: {elapsed:.2f}s")
    print(f"吞吐量: {total_tokens / elapsed:.1f} tokens/s")
    print(f"平均延迟: {elapsed / len(prompts):.2f}s per request")

    return elapsed, total_tokens


def benchmark_continuous_batching(engine, tokenizer, prompts, max_tokens):
    """Continuous Batching 基准测试"""
    print("\n" + "=" * 70)
    print("基准测试 2: Continuous Batching（新方式）")
    print("=" * 70)

    requests = []
    for prompt in prompts:
        prompt_ids = torch.tensor(tokenizer.encode(prompt))
        request = GenerationRequest(
            prompt=prompt,
            prompt_token_ids=prompt_ids,
            max_tokens=max_tokens,
            temperature=0.0,  # 确定性生成
        )
        requests.append(request)

    start = time.time()
    sequences = engine.generate_batch(requests)
    elapsed = time.time() - start

    total_tokens = sum(seq.num_generated_tokens for seq in sequences)

    print(f"处理请求数: {len(prompts)}")
    print(f"总生成 tokens: {total_tokens}")
    print(f"总耗时: {elapsed:.2f}s")
    print(f"吞吐量: {total_tokens / elapsed:.1f} tokens/s")
    print(f"平均延迟: {elapsed / len(prompts):.2f}s per request")

    return elapsed, total_tokens


def run_benchmark():
    """运行基准测试"""
    print("=" * 70)
    print("miniLLM Continuous Batching 性能基准测试")
    print("=" * 70)

    # 模型路径
    model_path = (
        Path.home()
        / ".cache/huggingface/hub/models--Qwen--Qwen-1_8B/snapshots/fa6e214ccbbc6a55235c26ef406355b6bfdf5eed"
    )

    if not model_path.exists():
        print(f"\n模型未找到: {model_path}")
        print("使用 Mock 模型进行演示...")

        from tests.test_model_runner import MockModel

        model = MockModel(vocab_size=1000)
        device = "cpu"

        class MockTokenizer:
            eos_token_id = 0

            def encode(self, text):
                return list(range(len(text.split())))

            def decode(self, token_ids):
                return " ".join([f"token_{tid}" for tid in token_ids])

        tokenizer = MockTokenizer()
    else:
        print(f"\n加载模型: {model_path}")
        model = load_model(str(model_path), device="cuda")
        tokenizer = TokenizerWrapper(str(model_path))
        device = "cuda"

    # 创建 Generator（串行）
    generator = Generator(model, device=device)

    # 创建 Engine（批量）
    config = SchedulerConfig(
        max_num_seqs=8,
        max_num_batched_tokens=2048,
    )
    engine = Engine(model, config, device=device)

    # 测试场景：多个不同长度的请求
    prompts = [
        "What is AI?",
        "Explain quantum computing.",
        "Write a poem.",
        "What is 2+2?",
        "Tell me about Python.",
        "Describe machine learning.",
        "What is deep learning?",
        "Explain neural networks.",
    ]

    max_tokens = 20

    print("\n测试配置:")
    print(f"- 请求数量: {len(prompts)}")
    print(f"- 每个请求生成: {max_tokens} tokens")
    print(f"- 设备: {device}")

    # 预热
    print("\n预热模型...")
    warmup_request = GenerationRequest(
        prompt="Warmup",
        prompt_token_ids=torch.tensor(tokenizer.encode("Warmup")),
        max_tokens=5,
    )
    generator.generate(warmup_request, verbose=False)

    # 运行基准测试
    time_serial, tokens_serial = benchmark_serial_generation(
        generator, tokenizer, prompts, max_tokens
    )

    time_batched, tokens_batched = benchmark_continuous_batching(
        engine, tokenizer, prompts, max_tokens
    )

    # 对比结果
    print("\n" + "=" * 70)
    print("性能对比")
    print("=" * 70)

    speedup = time_serial / time_batched
    throughput_improvement = (tokens_batched / time_batched) / (tokens_serial / time_serial)

    print("\n串行生成:")
    print(f"  耗时: {time_serial:.2f}s")
    print(f"  吞吐量: {tokens_serial / time_serial:.1f} tokens/s")

    print("\nContinuous Batching:")
    print(f"  耗时: {time_batched:.2f}s")
    print(f"  吞吐量: {tokens_batched / time_batched:.1f} tokens/s")

    print("\n性能提升:")
    print(f"  加速比: {speedup:.2f}x")
    print(f"  吞吐量提升: {throughput_improvement:.2f}x")

    if speedup > 1.5:
        print("\n✅ Continuous Batching 带来了显著的性能提升！")
    elif speedup > 1.0:
        print("\n✓ Continuous Batching 有一定性能提升")
    else:
        print("\n⚠️ 注意：在小批量场景下，性能提升可能不明显")
        print("   建议增加批量大小或使用更长的序列以体现优势")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    run_benchmark()
