# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 语言规范

**每次与用户沟通（包括解释、汇报、提问、总结）必须使用中文。**

## 项目概览

Mini-vLLM 是一个轻量级 LLM 推理引擎，实现了 Continuous Batching 和 PagedAttention 技术，提供 OpenAI 兼容的 API 接口。核心目标是在单 GPU 环境下实现高效的 LLM 推理服务。

## 开发命令

### 环境设置

本项目使用 **uv** 作为包管理工具，要求 **Python >= 3.12**，并在虚拟环境中运行。

```bash
# 激活虚拟环境（必须）
source .venv/bin/activate

# 使用 uv 安装核心依赖
uv pip install -e .

# 安装开发工具
uv pip install -e ".[dev,test]"

# 安装服务器组件
uv pip install -e ".[server]"

# 安装所有依赖
uv pip install -e ".[dev,test,server]"

# 如果没有 uv，安装它
pip install uv
```

### 测试

```bash
# 运行所有测试
pytest tests/ -v

# 跳过慢速测试（不加载真实模型）
pytest tests/ -m "not slow" -v

# 运行特定类型的测试
pytest tests/ -m integration      # 集成测试
pytest tests/ -m semantic         # 语义质量测试

# 并行测试
pytest tests/ -n auto

# 带覆盖率报告
pytest tests/ --cov=minivllm --cov-report=html
```

PagedAttention / Triton 相关测试位于 `tests/attention/`。

### 代码质量

```bash
# Ruff 检查和格式化
ruff check .
ruff format .

# 静态类型检查
mypy .

# 运行所有 pre-commit 检查
pre-commit run --all-files
```

**重要提醒**：
- **在每次 git commit 之前，务必先运行 `pre-commit run --all-files`**
- pre-commit 会自动检查和格式化代码，避免提交失败后重复操作
- 如果 pre-commit 修改了文件，需要重新 `git add` 后再提交
- **pre-commit 格式化代码后无需全量运行所有测试**（太慢了），只需运行少量快速测试验证即可

### 启动服务

两条入口（命令行参数 / 环境变量）都收敛到 `minivllm/launcher.py` 的
`run_server`，支持的开关一一对应：

```bash
# 方式一：命令行参数
mini-vllm serve --model /path/to/model

# 完整参数
mini-vllm serve \
    --model /path/to/qwen-1.8B \
    --host 0.0.0.0 \
    --port 8000 \
    --device cuda \
    --max-concurrent 8 \
    --max-model-len 2048 \
    --max-batch-tokens 2048 \
    --scheduling-policy fcfs   # 可选 priority

# 方式二：环境变量（.env.local 里的 MINIVLLM_* 变量）
cp .env.example .env.local    # 至少填 MINIVLLM_MODEL_PATH
set -a; source .env.local; set +a
python -m minivllm.server
```

张量并行下两条入口都会自举成 torchrun：CLI 重启 `minivllm.cli serve` 并转发原始
参数，env 入口重启 `minivllm.server`（配置随环境变量继承）。改动自举逻辑时，两条路都要顾。

### IDE 调试

1. 复制环境配置文件：`cp .env.example .env.local`
2. 修改 `.env.local` 中的模型路径等参数
3. 在 VS Code 中按 F5 选择 "调试 Mini-vLLM 服务器"（配置位于本地的 `.vscode/launch.json`，未入库；通过 `.env.local` 管理环境变量，支持断点调试和变量监视）

注意 `.env.local` 由 IDE 的 `envFile` 注入，代码里不读 dotenv；终端里要自己
`set -a; source .env.local; set +a`。

## 开发流程

**测试驱动开发**：
- 开发时一边开发一边写单元测试
- 整体完成后做端到端测试
- 注意测试的组织和命名
- 复用已有 fixture

## 架构设计

### 请求处理流程

```
用户请求 → FastAPI 路由 (server/routes.py) → InferenceService (service.py)
        → AsyncEngine (请求队列 + 后台工作线程) → Engine.step() → ModelRunner → Model
         ← SSE/JSON 响应 ← 统计追踪 ← Scheduler ← Continuous Batching ← PagedAttention
```

### 核心组件关系

1. **server/** - HTTP 层，处理 FastAPI 路由（routes.py）、OpenAI 协议适配（schemas.py）、SSE 流式响应
2. **service.py + streaming.py** - 服务层：InferenceService 负责 tokenize/decode、统计、引擎生命周期（模型加载在 `server/app.py` 里直接调 `load_model`）；streaming.py 负责增量 UTF-8 解码与 stop 前缀扣留
3. **async_engine.py** - 异步引擎，请求队列 + 单一后台工作线程，实现线程安全的并发推理，支持流式/非流式
4. **engine.py + model_runner.py** - 引擎层，`Engine.step()` 是全系统唯一的生成原语（schedule → execute → update）；ModelRunner 负责批次组装、前向与采样
5. **scheduler.py** - 调度器与调度策略（FCFS、Priority）、SchedulerConfig / SchedulerOutput
6. **attention/** - PagedAttention 实现
   - `block_manager.py`、`block_table.py`：物理 KV 池与逻辑块映射
   - `paged_attention_naive.py`：PyTorch 参考实现（可读性优先，CPU 可跑）
   - `paged_attention_triton.py`：Triton 优化内核（prefill/decode）
7. **triton_ops/** - 模型无关的标准 Triton 算子（纯推理，仅前向）
   - `rms_norm.py`、`rope.py`、`swiglu.py`：对应 `layers/` 中的 torch 参考实现（`rms_norm.py`、`mlp.py` 的 SwiGLU、`rotary_embedding.py` 的 RoPE）；`rms_norm.py` 还提供 `fused_add_rms_norm`（残差 add + RMSNorm），Qwen1 paged 路径使用
   - `switch.py`：`use_triton_ops()` 启用开关，由 `MINIVLLM_USE_TRITON_OPS` 控制
   - 与 `attention/` 的分工：这里放通用算子，`attention/` 放 PagedAttention 专用内核
8. **sequence.py + sampler.py** - Request/Sequence 状态管理与采样策略（Greedy, Temperature, Top-K, Top-P）
9. **distributed/** - 张量并行
   - `switch.py`：叶子模块，持有全局上下文与 `use_tp()`，任何代码都可安全导入
   - `context.py`：process group 的初始化/销毁；`comm.py`：集合通信封装（关闭时全为 no-op）
   - `tp_layers.py`：列/行/词表并行切分层；`commands.py`：driver 广播的指令
   - `bootstrap.py`：`--tp-size N` 自举成 torchrun
   - Qwen1 已接入；切分逻辑归层自己所有（`tp_load_weight`），加载器通过 `collect_weight_loaders` 分发
10. **layers/** - 可复用模型层：RMSNorm、MLP、RotaryEmbedding、GDN 注意力（Qwen3.5 使用）
   - `RMSNorm`、`SwiGLU_MLP` 会按开关转发到 `triton_ops`；`RotaryEmbedding` 本身不转发（只维护 fp32 的 inv_freq 与 cos/sin 表），Qwen1 的 RoPE Triton 分支在 `models/qwen/attention.py`，torch 实现保留作回退与对照
11. **models/** - 模型架构实现
   - `qwen/`: Qwen 1 系列（当前注册 `QWenLMHeadModel`）
   - `qwen3_5/`: Qwen 3.5 系列（GDN 注意力 + 新的 RoPE 实现，使用各自的 `Qwen3_5*` 层，不走 `triton_ops`）
   - 每个模型目录含 `model.py`、`decoder.py`、`attention.py`、`loader.py`
12. **config.py** - 模型配置（ModelConfig、Qwen3_5Config）
13. **loader.py** - 权重加载（文件发现、分片索引、SafeTensors/PyTorch 迭代器）
14. **tokenizer.py** - TokenizerWrapper（处理好 EOS token 默认值）

### 模型注册机制

模型注册表是 `minivllm/models/__init__.py` 里的显式字典，键为 HuggingFace
`config.json` 的 `architectures[0]`：

```python
MODELS: dict[str, tuple[type[BaseModel], type]] = {
    "QWenLMHeadModel": (QWenLMHeadModel, ModelConfig),
    "Qwen3_5ForConditionalGeneration": (Qwen3_5ForCausalLM, Qwen3_5Config),
}
```

添加新模型时：
1. 在 `minivllm/models/` 下创建模型目录
2. 复用 `minivllm/layers/` 中的通用层（RMSNorm、MLP、RotaryEmbedding 等）
3. 在 `MODELS` 里加一行（模型类 + 配置类）；不支持分页的模型设
   `supports_paged_attention = False`

### 关键设计要点

**AsyncEngine 线程模型**：
- 多个 HTTP 线程并发提交请求到队列，单个后台工作线程运行统一的生成循环
- 非流式请求通过 `Future` 返回结果，流式请求通过 `Queue` 逐 token 返回

**Continuous Batching 实现**：
- 使用 `Sequence` 对象跟踪每个请求的状态
- `Scheduler.running` 字典即当前批次，`schedule()` 每步决定加入哪些新序列
- 每个 forward 步骤后检查是否有序列完成，立即释放资源
- 新请求可以在任意时刻加入当前批次

**PagedAttention 设计**：
- KV Cache 被分割成固定大小的 blocks（通常 16 个 token）
- 使用 `BlockManager` / `BlockTable` 跟踪每个序列的物理 block 分配
- prefill 阶段：填充初始 prompt 的 KV cache
- decode 阶段：逐 token 生成，复用已缓存的 KV

**Paged 前向的性能不变量**：
- position_ids 每步只算一次；paged RoPE 不做逐层 `.item()` 越界检查，范围由 `Engine` 的 `max_model_len <= max_position_embeddings` 检查保证
- Qwen1 paged 路径只对每序列最后一个 token 做 `lm_head`，并用 `fused_add_rms_norm` 融合残差 add 与 RMSNorm
- Triton kernel 的循环上界保持运行时值，不要改回 `tl.constexpr`；否则会随上下文长度产生新的编译变体
- 混合批按 scheduler 的 decode-first 顺序，分别调用 decode/prefill kernel；`paged_attention_triton` 的 `decode_query_count` / `max_prefill_query_len` 由 `ModelRunner` 提供

**模型加载器架构**：
- `DefaultModelLoader` 自动处理分片权重（model-*.safetensors）
- 支持 SafeTensors 和 PyTorch 格式
- 根据 config.json 的 `architectures` 字段从模型注册表选择模型类
- 权重先在 CPU 上以 fp32 初始化加载，再整体 `model.to(device, dtype)` 转换
  （若先转 dtype 再加载，`param.data.copy_()` 会在目标 dtype 下做转换）

**Triton 算子开关**：
- `MINIVLLM_USE_TRITON_OPS`：留空/`1`/`true`/`yes`/`on` 启用（默认），`0`/`false`/`no`/`off` 禁用
- 禁用或运行在 CPU 上时，`layers/` 自动回退到 torch 参考实现
- 两条路径应保持数值等价，`tests/test_triton_ops_integration.py` 会逐 token 验证
- 调试数值问题时，可用 `triton_ops.switch.set_triton_ops(False)` 一键回退定位

**模型精度（dtype）**：
- `load_model(dtype=None)` 时采用 config 的 `torch_dtype`（两者默认都是 float16）。注意 Qwen3.5 checkpoint 的 `config.json` 实际用 `"dtype": "bfloat16"`，而配置类读取的是 `torch_dtype` 字段，因此当前仍按 fp16 加载；如需 bf16 要显式传 `dtype=torch.bfloat16`
- KV cache 的 dtype 跟随模型实际 dtype（由 `Engine` 从参数读取后传给 `Scheduler`）
- RoPE 的 `inv_freq` 与 cos/sin 表始终保持 fp32：它们是跨层共享的，
  一旦被 `Module.to(dtype)` 降精度就不可逆（见 `RotaryEmbedding._apply`）
- 采样前统一把 logits 升到 fp32：fp16 下对 15 万维做 softmax/cumsum/log 精度不足

**服务器循环导入注意**：
- `minivllm/__init__.py` 不应导入 server 模块
- CLI 使用延迟导入避免强制依赖 FastAPI
- server 和 service 模块可以互相导入，但需注意循环

## 测试标记说明

- `@pytest.mark.slow`: 需要加载真实模型的测试（~数十秒）
- `@pytest.mark.integration`: 集成测试，测试多个组件协作
- `@pytest.mark.semantic`: 语义质量测试，验证生成内容的正确性
- `@pytest.mark.comparison`: 输出对比测试，与参考实现比较

## 模型支持

当前已测试：
- Qwen-1.8B (Qwen 一代架构)
- Qwen3.5 系列（GDN 注意力 + 新的 RoPE 和注意力实现）

## 参考资料

**vLLM 源码**：本地已克隆 vLLM（路径按你的环境）。
需要参考时，直接读取本地代码，无需联网搜索或下载。

## 注意事项

- PagedAttention 的 block_size 必须在 prefill 和 decode 阶段保持一致
- 使用 Triton PagedAttention 内核时，`block_size` 必须是 2 的幂（kernel 用 `tl.arange(0, block_size)`）；prefill 的 query tile `block_m` 目前固定为 32，调大需考虑 shared memory 上限
- Continuous Batching 依赖 `Sequence.finished` 属性（由 `should_stop()` / `mark_finished()` 维护）正确判断完成状态
- 服务器的 tokenizer 初始化必须处理好 EOS token 的默认值
- **张量并行下模型前向只能由 `AsyncEngine` 的 worker 线程执行**：各 rank 靠
  该线程循环体第一句 `_command_tick()` 保持 lockstep，任何其它线程（如 HTTP
  线程）跑前向都会发起无人匹配的集合通信，让所有 rank 挂死到超时
  （`comm.register_collective_thread` 会把这类调用变成立刻报错）
- 张量并行下 KV cache 的 `num_kv_heads`、设备（`cuda:N`）都必须按 rank 配置
- 慢速模型测试会加载数 GB 的权重，不要并行运行慢速测试
- 禁止提交模型权重、API key、`.env.local` 或机器特定路径

## Agent skills

### Issue tracker

Issues are tracked in GitHub Issues via `gh`. See `docs/agents/issue-tracker.md`.

### Triage labels

Use the default triage labels: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Use the single-context layout. See `docs/agents/domain.md`.
