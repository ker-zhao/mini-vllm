"""
示例：使用 Scheduler 和 Continuous Batching

演示如何使用 Mini-vLLM 的 Engine 进行高效的批量推理
"""

import time
from pathlib import Path

import torch

from minivllm import Engine, SchedulerConfig, SchedulingPolicy, load_model
from minivllm.sequence import GenerationRequest
from minivllm.tokenizer import TokenizerWrapper


def example_single_generation(engine, tokenizer):
    """示例 1：单个请求生成"""
    print("\n" + "=" * 60)
    print("示例 1：单个请求生成")
    print("=" * 60)

    prompt = "Hello, how are you today?"
    prompt_ids = torch.tensor(tokenizer.encode(prompt))

    request = GenerationRequest(
        prompt=prompt,
        prompt_token_ids=prompt_ids,
        max_tokens=20,
        temperature=0.7,
    )

    print(f"Prompt: {prompt}")
    print("Generating...")

    start = time.time()
    sequence = engine.generate(request)
    elapsed = time.time() - start

    output = tokenizer.decode(sequence.generated_token_ids)
    print(f"Output: {output}")
    print(f"Generated {sequence.num_generated_tokens} tokens in {elapsed:.2f}s")
    print(f"Speed: {sequence.num_generated_tokens / elapsed:.1f} tokens/s")


def example_batch_generation(engine, tokenizer):
    """示例 2：批量生成（Continuous Batching）"""
    print("\n" + "=" * 60)
    print("示例 2：批量生成（Continuous Batching）")
    print("=" * 60)

    prompts = [
        "What is the capital of France?",
        "Explain quantum computing in simple terms.",
        "Write a haiku about programming.",
        "What is 2+2?",
        "Tell me a joke.",
    ]

    # 创建请求
    requests = []
    for i, prompt in enumerate(prompts):
        prompt_ids = torch.tensor(tokenizer.encode(prompt))
        request = GenerationRequest(
            prompt=prompt,
            prompt_token_ids=prompt_ids,
            max_tokens=30,
            temperature=0.7,
            request_id=f"batch-{i}",
        )
        requests.append(request)

    print(f"Processing {len(requests)} requests in parallel...")
    start = time.time()
    sequences = engine.generate_batch(requests)
    elapsed = time.time() - start

    # 输出结果
    total_tokens = 0
    for i, (prompt, sequence) in enumerate(zip(prompts, sequences, strict=False)):
        output = tokenizer.decode(sequence.generated_token_ids)
        print(f"\n[{i + 1}] Prompt: {prompt}")
        print(f"    Output: {output}")
        print(f"    Tokens: {sequence.num_generated_tokens}")
        total_tokens += sequence.num_generated_tokens

    print(f"\nTotal: {total_tokens} tokens in {elapsed:.2f}s")
    print(f"Throughput: {total_tokens / elapsed:.1f} tokens/s")


def example_streaming_generation(engine, tokenizer):
    """示例 3：流式生成"""
    print("\n" + "=" * 60)
    print("示例 3：流式生成")
    print("=" * 60)

    prompt = "Once upon a time"
    prompt_ids = torch.tensor(tokenizer.encode(prompt))

    request = GenerationRequest(
        prompt=prompt,
        prompt_token_ids=prompt_ids,
        max_tokens=50,
        temperature=0.8,
    )

    print(f"Prompt: {prompt}")
    print("Streaming output: ", end="", flush=True)

    token_count = 0
    for token_id, _logprob in engine.generate_stream(request):
        token_text = tokenizer.decode([token_id])
        print(token_text, end="", flush=True)
        token_count += 1

    print(f"\n\nGenerated {token_count} tokens")


def example_priority_scheduling():
    """示例 4：优先级调度"""
    print("\n" + "=" * 60)
    print("示例 4：优先级调度")
    print("=" * 60)

    # 使用优先级调度
    SchedulerConfig(
        max_num_seqs=2,  # 只能同时处理 2 个请求
        max_num_batched_tokens=512,
        policy=SchedulingPolicy.PRIORITY,
    )

    # 注意：这里需要重新创建 engine
    print("创建优先级调度的 Engine（需要真实模型）")
    print("High priority 请求会优先被处理")


def example_continuous_batching_demo(engine, tokenizer):
    """示例 5：Continuous Batching 的优势"""
    print("\n" + "=" * 60)
    print("示例 5：Continuous Batching 演示")
    print("=" * 60)

    # 创建不同长度的请求
    requests = [
        GenerationRequest(
            prompt="Short",
            prompt_token_ids=torch.tensor(tokenizer.encode("Short")),
            max_tokens=5,  # 短请求
            request_id="short",
        ),
        GenerationRequest(
            prompt="Medium length prompt",
            prompt_token_ids=torch.tensor(tokenizer.encode("Medium length prompt")),
            max_tokens=15,  # 中等长度
            request_id="medium",
        ),
        GenerationRequest(
            prompt="This is a longer prompt",
            prompt_token_ids=torch.tensor(tokenizer.encode("This is a longer prompt")),
            max_tokens=30,  # 长请求
            request_id="long",
        ),
    ]

    print("处理 3 个不同长度的请求：")
    print("- 短请求：5 tokens")
    print("- 中请求：15 tokens")
    print("- 长请求：30 tokens")
    print("\nContinuous Batching 会自动管理：")
    print("✓ 短请求完成后立即释放资源")
    print("✓ 长请求继续运行")
    print("✓ 新请求可以立即加入批次\n")

    sequences = engine.generate_batch(requests)

    for seq in sequences:
        print(
            f"{seq.request_id:8s}: generated {seq.num_generated_tokens} tokens, "
            f"reason={seq.finish_reason}"
        )


def example_monitoring(engine):
    """示例 6：监控和统计"""
    print("\n" + "=" * 60)
    print("示例 6：监控和统计")
    print("=" * 60)

    stats = engine.get_stats()
    print(f"Waiting requests: {stats['num_waiting']}")
    print(f"Running requests: {stats['num_running']}")
    print(f"Finished requests: {stats['num_finished']}")


def main():
    """主函数"""
    print("=" * 60)
    print("Mini-vLLM Scheduler 和 Continuous Batching 示例")
    print("=" * 60)

    # 模型路径（需要根据实际情况修改）
    model_path = (
        Path.home()
        / ".cache/huggingface/hub/models--Qwen--Qwen-1_8B/snapshots/fa6e214ccbbc6a55235c26ef406355b6bfdf5eed"
    )

    if not model_path.exists():
        print(f"\n错误：模型未找到: {model_path}")
        print("\n使用 Mock 模型运行部分示例...")

        # 使用 mock 模型进行演示
        from tests.test_model_runner import MockModel

        model = MockModel(vocab_size=1000)
        device = "cpu"

        # 创建简单的 tokenizer mock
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

    # 创建配置
    config = SchedulerConfig(
        max_num_seqs=8,
        max_num_batched_tokens=2048,
        max_model_len=2048,
        policy=SchedulingPolicy.FCFS,
        eos_token_id=tokenizer.eos_token_id,  # 传入模型的 EOS token ID
    )

    # 创建 Engine
    print("\n创建 Engine...")
    engine = Engine(model, config, device=device)
    print("✓ Engine 创建成功")

    # 运行示例
    try:
        example_single_generation(engine, tokenizer)
        example_batch_generation(engine, tokenizer)
        example_streaming_generation(engine, tokenizer)
        example_continuous_batching_demo(engine, tokenizer)
        example_monitoring(engine)
        example_priority_scheduling()

        print("\n" + "=" * 60)
        print("所有示例运行完成！")
        print("=" * 60)

    except Exception as e:
        print(f"\n错误: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
