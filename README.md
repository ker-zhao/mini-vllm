# Mini-vLLM

A lightweight LLM inference engine built from scratch — Continuous Batching, PagedAttention, Triton kernels, and an OpenAI-compatible HTTP API.

[![CI](https://github.com/ker-zhao/mini-vllm/actions/workflows/ci.yml/badge.svg)](https://github.com/ker-zhao/mini-vllm/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![API: OpenAI-compatible](https://img.shields.io/badge/API-OpenAI--compatible-purple.svg)](#quick-start)

## Key Features

- **Continuous Batching** — requests join and leave the batch dynamically; finished sequences release their KV blocks immediately.
- **PagedAttention with Triton kernels** — block-based KV cache with paged prefill/decode kernels, plus Triton RMSNorm, RoPE, and SwiGLU (with a torch fallback).
- **OpenAI-compatible HTTP API** — `/v1/completions` with SSE streaming, stop sequences, and greedy / temperature / top-k / top-p sampling.
- **Tensor Parallelism** — Megatron-style intra-layer sharding via `--tp-size` (Qwen1), auto-bootstrapped with `torchrun`.

## Installation

Requires Python 3.12+, PyTorch 2.0+, and a CUDA GPU for PagedAttention and Triton kernels. Qwen-1.8B fp16 weights are about 3.7 GB; leave headroom for the KV cache and batch activations.

```bash
git clone https://github.com/ker-zhao/mini-vllm.git
cd mini-vllm
uv venv && source .venv/bin/activate
uv pip install -e ".[server]"
```

For development, add the `dev` and `test` extras: `uv pip install -e ".[dev,test,server]"`. Plain `pip` works too.

## Model Download

```bash
hf download Qwen/Qwen-1.8B --local-dir ~/models/Qwen-1.8B
```

Any local HuggingFace-format directory works, including sharded SafeTensors (`model-*.safetensors`) and PyTorch (`.bin`) checkpoints.

## Quick Start

```bash
mini-vllm serve --model ~/models/Qwen-1.8B
```

```bash
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen","prompt":"Once upon a time","max_tokens":32}'
```

```json
{
  "id": "cmpl-...",
  "object": "text_completion",
  "created": 1700000000,
  "model": "Qwen-1.8B",
  "choices": [
    {"index": 0, "text": "...", "finish_reason": "length", "logprobs": null}
  ],
  "usage": {"prompt_tokens": 4, "completion_tokens": 32, "total_tokens": 36}
}
```

Check readiness with `curl http://localhost:8000/health`. Interactive API docs: <http://localhost:8000/docs>. Set `"stream": true` for SSE (`data: {...}` chunks ending with `data: [DONE]`).

## Supported Models

| Model | `config.json` architecture | PagedAttention | Tensor Parallelism |
|---|---|---|---|
| Qwen1 (tested: Qwen-1.8B) | `QWenLMHeadModel` | Yes (Triton kernels) | Yes |
| Qwen3.5 | `Qwen3_5ForConditionalGeneration` | No (standard KV cache; GDN layers keep recurrent state) | No |

Qwen3.5 currently supports fewer features: single-GPU inference with a standard KV cache only. New architectures are registered in `minivllm/models/__init__.py`.

## Benchmark

- **Hardware:** RTX 4060 Ti 16 GB · **Model:** Qwen-1.8B (fp16) · **Baseline:** vLLM 0.23.0
- **Workload:** 16 requests, input and max output lengths sampled from 128–512 tokens, greedy sampling, EOS ignored, 3 rounds. Each round generates 4,804 output tokens; timing excludes model loading and warmup.

| Engine | Run 1 | Run 2 | Run 3 | Output throughput (median) |
|---|---:|---:|---:|---:|
| Mini-vLLM 0.1.0 (optimized) | 12.19 s | 11.91 s | 12.05 s | **398.7 tok/s** |
| vLLM 0.23.0 | 11.37 s | 11.41 s | 11.52 s | **420.9 tok/s** |

In this single-machine run, vLLM was about **1.06×** faster; Mini-VLLM reached about **95%** of vLLM. Before the host-synchronization and kernel optimizations, Mini-VLLM measured 251.13 tok/s on the same workload.

Reproduce end-to-end with [`benchmarks/compare_offline.py`](benchmarks/compare_offline.py), inspect per-step timings with [`benchmarks/profile_offline.py`](benchmarks/profile_offline.py), and see [`docs/benchmark-qwen1.md`](docs/benchmark-qwen1.md) for full measurement notes.

## Development

```bash
pytest -m "not slow"        # fast suite, no model weights
pytest tests/               # full suite (loads multi-GB checkpoints)
ruff check . && ruff format .
mypy .
pre-commit run --all-files  # required before committing
```

See [`docs/guide.md`](docs/guide.md) for a guided reading path through the source, Triton kernels, tensor parallelism, and API details. Development conventions live in [`CLAUDE.md`](CLAUDE.md) and [`AGENTS.md`](AGENTS.md).

## Contributing

Contributions are welcome. See [`CONTRIBUTING.md`](CONTRIBUTING.md) for setup, tests, and pull-request expectations. Please report security issues privately as described in [`SECURITY.md`](SECURITY.md).

## License

[MIT](LICENSE) © 2026 ker-zhao
