# Repository Guidelines

## Project Structure & Module Organization

Runtime code lives in `minivllm/`. The main layers are `engine.py` + `model_runner.py` (execution), `scheduler.py` (request batching), `attention/` (paged attention reference and Triton kernels), `sequence.py` + `sampler.py` (request state and sampling), `models/` (Qwen implementations), `loader.py` (weight loading), and `server/`/`service.py`/`streaming.py` (HTTP/API integration). Configuration lives in `minivllm/config.py`, and both launch entry points are driven by the `OPTIONS` table in `minivllm/launcher.py`; reusable layers and utilities are in `layers/` and `utils.py`. Tests are under `tests/`, with attention-specific tests in `tests/attention/`. Put examples in `examples/` and performance experiments in `benchmarks/`. User-facing usage documentation lives in `README.md`, while architecture and development conventions live in `CLAUDE.md`; deeper material lives in `docs/` (for example `docs/guide.md`).

## Build, Test, and Development Commands

Use Python 3.12 with `uv`:

```bash
uv pip install -e ".[dev,test,server]"
pytest -m "not slow"                 # fast local suite
pytest tests/                         # full suite; model tests need substantial RAM/GPU
pytest tests/test_scheduler.py -q     # focused test file
ruff check . && ruff format .         # lint and format
mypy .
pre-commit run --all-files
mini-vllm serve --model /path/to/model --device cuda
```

Do not run slow model tests in parallel; they may load multi-gigabyte checkpoints. Use `scripts/start_server.sh` as a local launch example; it checks the model path and server dependencies before invoking `mini-vllm serve`.

## Coding Style & Naming Conventions

Follow Ruff's `pyproject.toml` configuration: four spaces, double quotes, a 100-character target line length, and import sorting. Use `snake_case` for modules, functions, and variables; `CapWords` for classes; and test names beginning with `test_`. Preserve established mathematical and Hugging Face model names where Ruff permits them. Keep server imports lazy so core installation does not require FastAPI.

## Testing Guidelines

Pytest discovers `tests/test_*.py` and `test_*` functions. Mark resource-heavy or environment-dependent cases with `@pytest.mark.slow`; use `integration`, `semantic`, and `comparison` for their respective test categories. Add or update focused tests with each behavior change, then run the relevant fast subset and any affected marked tests. Use `pytest --cov=minivllm` when coverage is useful; no fixed percentage is configured.

## Commit & Pull Request Guidelines

Use short imperative Conventional Commit-style subjects, matching repository history: `feat:`, `fix:`, `docs:`, `test:`, `chore:`, `refactor:`, or `build:` (Chinese detail is acceptable when consistent with the change). Keep commits focused. Pull requests should explain the behavior and rationale, link an issue when applicable, list validation commands and environment/model requirements, and include API output or screenshots when changing HTTP behavior. Run `pre-commit run --all-files` before requesting review.

## Configuration & Security

Never commit model weights, API keys, `.env.local`, or machine-specific paths. Start from `.env.example`; pass model locations explicitly via `--model` or `MINIVLLM_MODEL_PATH`. Verify `block_size` consistency across prefill/decode paths and document CUDA/Triton assumptions when changing attention kernels.
