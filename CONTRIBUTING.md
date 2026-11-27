# Contributing to Mini-vLLM

Thanks for your interest in Mini-vLLM. This is a learning-oriented inference engine, so
readable code and focused changes matter as much as raw performance.

## Development setup

Requirements: Python 3.12+, [uv](https://docs.astral.sh/uv/), and a CUDA GPU for
PagedAttention/Triton work. The fast test suite runs on CPU.

```bash
git clone https://github.com/ker-zhao/mini-vllm.git
cd mini-vllm
uv venv && source .venv/bin/activate
uv pip install -e ".[dev,test,server]"
```

For a CPU-only environment, install CPU PyTorch explicitly:

```bash
uv pip install --torch-backend cpu -e ".[dev,test,server]"
```

## Before opening a pull request

Run the same checks as CI:

```bash
pre-commit run --all-files
pytest -m "not slow"
```

If your change touches real model execution, also run the slow suite with a local
checkpoint:

```bash
pytest -m slow
```

Do not run slow model tests in parallel; each one loads multi-GB weights.

## Code conventions

- Format and lint with Ruff; type-check with mypy. Both are configured in `pyproject.toml`.
- Keep hot paths simple. Prefer a clear torch implementation with a documented fallback
  over an opaque fused kernel unless the benchmark justifies the complexity.
- Add a unit test for new behavior. Reuse the fixtures in `tests/conftest.py`.
- Preserve the invariants documented in `CLAUDE.md`, especially the paged-forward
  performance invariants (position IDs computed once per step, runtime Triton loop
  bounds, decode/prefill mixed-batch split).
- When changing a kernel or the scheduler, include before/after measurements and the
  exact command used. Use `benchmarks/compare_offline.py` and
  `benchmarks/profile_offline.py`; record hardware, PyTorch/Triton/vLLM versions, and
  the workload SHA-256 printed by the benchmark.

## Adding a model

1. Create a package under `minivllm/models/`.
2. Reuse `minivllm/layers/` where possible (RMSNorm, MLP, RoPE, attention utilities).
3. Register the architecture in `minivllm/models/__init__.py` using the value from
   `config.json`'s `architectures[0]`.
4. Set `supports_paged_attention = False` if the model cannot use the paged KV path.
5. Add loading and numerical-equivalence tests.

## Pull requests

- Keep each commit focused and explain the motivation in the commit message.
- Describe the change, the tests you ran, and any benchmark numbers in the PR.
- Do not commit model weights, API keys, `.env.local`, generated caches, or
  machine-specific absolute paths.
- For security issues, follow `SECURITY.md` instead of opening a public issue.

## Reporting bugs

Include the model, GPU, Python/PyTorch/Triton versions, the exact command, and the
smallest prompt or test case that reproduces the problem.
