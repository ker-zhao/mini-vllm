# Mini-VLLM Guide

Everything beyond the README: API details, tensor parallelism, deployment, troubleshooting, and a guided path through the source.

## HTTP API

| Endpoint | Method | Description |
|---|---|---|
| `/v1/completions` | POST | Text completion (single, batch, or streaming) |
| `/v1/models` | GET | List the loaded model |
| `/v1/models/{model_id}` | GET | Model information |
| `/health` | GET | Health check |
| `/stats` | GET | Engine and service statistics |
| `/stats/reset` | POST | Reset service statistics |
| `/docs` | GET | Swagger UI |

### Semantics worth knowing

- **`model` is not validated.** The server loads one model, so the request field can be any value. The `model` in the response is the model directory name (for example `Qwen-1.8B`), not the value from the request. When loading directly from a HuggingFace cache snapshot, this is the snapshot hash directory name.
- **`stop` matches complete token sequences.** Each stop string is encoded once, then matched against the full generated token sequence — not as a substring. If several stops match, the longest one wins. The matched text is never included in the output. For streaming, a suffix that could still become a stop sequence is held back, so output may lag by up to the longest stop length in tokens.
- **`finish_reason` is normalized to OpenAI values.** The engine tracks more detailed internal reasons:

  | Internal | External |
  |---|---|
  | `eos`, `stop_token`, `aborted` | `stop` |
  | `max_tokens`, `length` | `length` |

- **`n` must be 1.** Batch prompts (`prompt` as a list) are supported for non-streaming requests only.
- **Full request schema:** see `/docs` for every parameter and its default.

## Tensor Parallelism

```bash
mini-vllm serve --model ~/models/Qwen-1.8B --tp-size 2
```

`--tp-size > 1` re-executes the entry point under `torchrun` automatically. You can also launch it yourself:

```bash
torchrun --nproc_per_node=2 -m minivllm.cli serve --model ~/models/Qwen-1.8B --tp-size 2
```

Sharding is Megatron-style:

- Q/K/V projections split by attention head.
- `c_proj` / `down_proj` are row-parallel with an all-reduce; `gate` / `up_proj` are column-parallel.
- `wte` / `lm_head` split by vocabulary; the KV cache splits by KV head.
- RMSNorm and RoPE tables are replicated on every rank.

Constraints:

- Qwen1 only.
- `vocab_size`, `num_attention_heads`, `num_key_value_heads`, and the MLP intermediate size must be divisible by `tp_size`.
- Incompatible with `--reload`.
- Model forward passes must run on the `AsyncEngine` worker thread. Running a forward pass from another thread issues an unmatched collective and hangs every rank.

NCCL refuses two ranks on one GPU. To validate the control flow on a single device, use gloo:

```bash
mini-vllm serve --model ~/models/Qwen-1.8B --tp-size 2 --device cuda:0 --tp-backend gloo
```

This validates control flow and numerics, but does not replace a real multi-GPU NCCL run.

Verification:

- `pytest tests/test_tp_equivalence.py` — TP=2 vs TP=1 logits and greedy output (real model).
- `pytest tests/test_tp_control_flow.py` — request broadcast, abort, and aligned shutdown (tiny model).
- `pytest tests/distributed/` — sharding logic on CPU.
- `torchrun --nproc_per_node=2 scripts/tp_smoke_test.py --model <path> --device cuda:0 --backend gloo`
- `scripts/check_tp_shutdown.sh <model>` — verify that SIGTERM stops every rank cleanly.

## Deployment

### systemd

```ini
[Unit]
Description=Mini-VLLM inference server
After=network.target

[Service]
User=your-user
WorkingDirectory=/path/to/mini-vllm
Environment="PATH=/path/to/venv/bin"
ExecStart=/path/to/venv/bin/mini-vllm serve --model /path/to/model --host 0.0.0.0 --port 8000
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

### Nginx and SSE

Streaming responses must not be buffered by the proxy:

```nginx
location / {
    proxy_pass http://127.0.0.1:8000;
    proxy_http_version 1.1;
    proxy_set_header Host $host;
    proxy_set_header X-Real-IP $remote_addr;

    # SSE: forward each token as it is generated.
    proxy_buffering off;
    proxy_cache off;
    proxy_read_timeout 300s;
    proxy_send_timeout 300s;
}
```

> The `Dockerfile` and `docker-compose.yml` in this repository are currently unmaintained. Run from source or use systemd.

## Troubleshooting

**Can I run without a GPU?** Model loading and the torch reference path work on CPU, but PagedAttention and Triton kernels require CUDA. The HTTP server does not expose a switch; use the Python API with `SchedulerConfig(enable_paged_attention=False)`.

**Out of GPU memory?** Reduce `--max-model-len`, then `--max-concurrent` / `--max-batch-tokens`, then try `--tp-size 2`, then a smaller model.

**Streaming arrives all at once?** The reverse proxy is buffering. Set `proxy_buffering off;`.

**Tensor parallelism hangs or fails to start?** First run the gloo single-GPU simulation above; then check the divisibility constraints and make sure `--reload` is off.

**`unrecognized arguments: --verbose`?** `-v` / `--verbose` is a top-level flag: `mini-vllm -v serve ...`.

**Requests queue even though the GPU looks idle?** The server is single-process by design. Do not run multiple uvicorn workers — each process loads a full copy of the model. Concurrency comes from Continuous Batching.

## Triton kernels

- `MINIVLLM_USE_TRITON_OPS` — unset or `1` / `true` / `yes` / `on` enables Triton kernels (default); `0` / `false` / `no` / `off` disables them.
- With the switch off, or on CPU, `minivllm.layers` falls back to the torch reference implementations.
- Both paths are expected to be numerically equivalent; `tests/test_triton_ops_integration.py` checks this token by token.
- To isolate a numerical issue at runtime:

  ```python
  from minivllm.triton_ops.switch import set_triton_ops

  set_triton_ops(False)  # None restores the environment-variable behavior
  ```

## Reading the source

Request flow:

```
POST /v1/completions
  → server/routes.py        OpenAI protocol mapping
  → service.py              tokenize / decode / statistics
  → async_engine.py         request queue + single worker thread
  → engine.py               Engine.step()
       ├─ scheduler.py      who runs this step, and how much
       ├─ model_runner.py   batch assembly → forward → sampling
       └─ scheduler.py      write back, detect completion, free blocks
```

Read the core files in this order:

| # | File | What to understand |
|---|---|---|
| 1 | `minivllm/sequence.py` | `GenerationRequest` (immutable intent) vs `Sequence` (mutable runtime state). |
| 2 | `minivllm/attention/block_table.py` | The logical-to-physical block mapping — all of PagedAttention's indirection. |
| 3 | `minivllm/attention/block_manager.py` | The physical KV pool: allocate, free, and hand out per-layer tensors. |
| 4 | `minivllm/scheduler.py` | Continuous Batching: admission, mixed prefill/decode, immediate release. |
| 5 | `minivllm/model_runner.py` | Batch assembly for the paged and standard KV-cache paths. |
| 6 | `minivllm/engine.py` | `step()` = schedule → execute → update. |
| 7 | `minivllm/async_engine.py` | The thread boundary and the only tensor-parallel sync point. |
| 8 | `minivllm/service.py` + `minivllm/server/routes.py` | Text, streaming decode, and the OpenAI protocol. |

`Sequence.num_computed_tokens` is the single source of truth for how many tokens have been written to the KV cache; everything else derives from it. Each core file starts with a guided header listing its prerequisites and invariants.
