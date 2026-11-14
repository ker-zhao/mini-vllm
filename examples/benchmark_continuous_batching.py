"""
性能基准：对比"一次一个请求"与 Continuous Batching 的吞吐。

两个模式用的是**同一条引擎代码路径**，只差 `max_num_seqs`：

- 串行：`max_num_seqs=1`，每轮只能有一个序列参与 forward；
- 批处理：`max_num_seqs=8`，多个序列共享同一个 forward。

这样对比才公平——如果串行用另一套生成循环，测到的差异里就混进了"两份代码"
本身的开销，而不只是 batching 的收益。
"""

import time
from pathlib import Path

import torch

from minivllm import Engine, SchedulerConfig, load_model
from minivllm.sequence import GenerationRequest
from minivllm.tokenizer import TokenizerWrapper


def _make_requests(prompts: list[str], tokenizer, max_tokens: int) -> list[GenerationRequest]:
    return [
        GenerationRequest(
            prompt=prompt,
            prompt_token_ids=torch.tensor(tokenizer.encode(prompt)),
            max_tokens=max_tokens,
            temperature=0.0,  # 确定性生成，便于复现
        )
        for prompt in prompts
    ]


def run_engine(engine: Engine, requests: list[GenerationRequest]) -> tuple[float, int]:
    """跑一轮并返回 (耗时秒, 总生成 token 数)。"""
    start = time.time()
    sequences = engine.generate_batch(requests)
    elapsed = time.time() - start
    return elapsed, sum(seq.num_generated_tokens for seq in sequences)


def report(title: str, elapsed: float, total_tokens: int, num_requests: int) -> None:
    print(f"\n{title}")
    print(f"  处理请求数    : {num_requests}")
    print(f"  总生成 tokens : {total_tokens}")
    print(f"  总耗时        : {elapsed:.2f}s")
    print(f"  吞吐量        : {total_tokens / elapsed:.1f} tokens/s")
    print(f"  平均延迟      : {elapsed / num_requests:.2f}s/request")


def run_benchmark() -> None:
    print("=" * 70)
    print("Mini-vLLM Continuous Batching 性能基准")
    print("=" * 70)

    model_path = (
        Path.home()
        / ".cache/huggingface/hub/models--Qwen--Qwen-1_8B/snapshots"
        / "fa6e214ccbbc6a55235c26ef406355b6bfdf5eed"
    )

    if model_path.exists():
        print(f"\n加载模型: {model_path}")
        model = load_model(str(model_path), device="cuda")
        tokenizer = TokenizerWrapper(str(model_path))
        device = "cuda"
        model_config = model.config
    else:
        print(f"\n模型未找到: {model_path}，改用 Mock 模型演示")
        from tests.test_model_runner import MockModel

        model = MockModel(vocab_size=1000)
        device = "cpu"

        class MockTokenizer:
            eos_token_id = 0

            def encode(self, text: str) -> list[int]:
                return list(range(len(text.split())))

            def decode(self, token_ids):
                return " ".join(f"token_{tid}" for tid in token_ids)

        tokenizer = MockTokenizer()
        model_config = None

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

    def make_engine(max_num_seqs: int) -> Engine:
        # 两个模式用同一份代码，只差调度并发度
        return Engine(
            model,
            SchedulerConfig(
                max_num_seqs=max_num_seqs,
                max_num_batched_tokens=2048,
                enable_paged_attention=model_config is not None,
            ),
            device=device,
            model_config=model_config,
        )

    # 预热（首次 forward 会触发 Triton 内核编译，不应计入计时）
    make_engine(8).generate_batch(_make_requests(["Warmup"], tokenizer, 5))

    # 串行：每轮只调度 1 个序列
    t_serial, tokens_serial = run_engine(
        make_engine(1), _make_requests(prompts, tokenizer, max_tokens)
    )
    report("串行（max_num_seqs=1）", t_serial, tokens_serial, len(prompts))

    # 批处理：每轮最多 8 个序列
    t_batch, tokens_batch = run_engine(
        make_engine(8), _make_requests(prompts, tokenizer, max_tokens)
    )
    report("Continuous Batching（max_num_seqs=8）", t_batch, tokens_batch, len(prompts))

    print("\n" + "=" * 70)
    print(
        f"加速比: {t_serial / t_batch:.2f}x    "
        f"吞吐提升: {(tokens_batch / t_batch) / (tokens_serial / t_serial):.2f}x"
    )
    print("=" * 70)


if __name__ == "__main__":
    run_benchmark()
