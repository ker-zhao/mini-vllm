# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概览

miniLLM 是一个轻量级 LLM 推理引擎，实现了 Continuous Batching 和 PagedAttention 技术，提供 OpenAI 兼容的 API 接口。核心目标是在单 GPU 环境下实现高效的请理推理服务。

## 开发命令

### 环境设置

本项目使用 **uv** 作为包管理工具，并在虚拟环境中运行。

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
pytest tests/ --cov=minillm --cov-report=html
```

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

### 启动服务
```bash
# 基本启动（需要提供模型路径）
minillm serve --model /path/to/model

# 完整参数
minillm serve \
    --model /path/to/qwen-1.8B \
    --host 0.0.0.0 \
    --port 8000 \
    --device cuda \
    --max-concurrent 8
```

### IDE 调试

**配置步骤**：
1. 复制环境配置文件：`cp .env.example .env.local`
2. 修改 `.env.local` 中的模型路径等参数
3. 在 VS Code 中按 F5 选择 "调试 miniLLM 服务器"

**VS Code 配置**：
- 使用 `.vscode/launch.json` 中的 "调试 miniLLM 服务器" 配置
- 通过 `.env.local` 文件管理环境变量
- 支持断点调试和变量监视

详细说明请参考：`docs/DEBUGGING.md`

## 开发流程

**测试驱动开发**：
- 开发时一边开发一边写单元测试
- 整体完成后做端到端测试
- 注意测试的组织和命名
- 复用已有 fixture

## 架构设计

### 请求处理流程
```
用户请求 → FastAPI 路由 → InferenceService → Engine → ModelRunner → Model
         ← SSE/JSON响应 ←   统计追踪   ← 调度器 ← Continuous Batching ← PagedAttention
```

### 核心组件关系

1. **server/** - HTTP 层，处理 FastAPI 路由、OpenAI 协议适配、SSE 流式响应
2. **service/** - 服务层，封装参数验证、统计信息、请求响应转换
3. **core/** - 引擎层，包含 Engine 和 ModelRunner
   - Engine: 管理调度器和执行器的协调
   - ModelRunner: 实现 Continuous Batching，负责批次管理和模型调用
4. **scheduler/** - 调度策略实现（FCFS、Priority）
5. **attention/** - PagedAttention 实现
   - `paged_attention_naive.py`: 朴素 PyTorch 实现
   - `triton_*.py`: Triton 优化内核（prefill/decode）
6. **generation/** - 采样策略（Greedy, Temperature, Top-K, Top-P）
7. **models/** - 模型架构实现
   - `qwen/`: Qwen 1/2 系列
   - `qwen3_5/`: Qwen 3.5 系列（新架构）

### 关键设计要点

**Continuous Batching 实现**：
- 使用 `Sequence` 对象跟踪每个请求的状态
- `SequenceBatch` 管理当前批次，支持动态添加/移除序列
- 每个 forward 步骤后检查是否有序列完成，立即释放资源
- 新请求可以在任意时刻加入当前批次

**PagedAttention 设计**：
- KV Cache 被分割成固定大小的 blocks（通常 16 个 token）
- 使用 `BlockTable` 跟踪每个序列的物理 block 分配
- prefill 阶段：填充初始 prompt 的 KV cache
- decode 阶段：逐 token 生成，复用已缓存的 KV

**模型加载器架构**：
- `ModelLoader` 自动处理分片权重（model-*.safetensors）
- 支持 SafeTensors 和 PyTorch 格式
- 根据 config.json 中的 model_type 选择正确的模型类

**服务器循环导入注意**：
- `minillm/__init__.py` 不应导入 server 模块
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
- Qwen3.5 系列（新的 RoPE 和注意力实现）

添加新模型时：
1. 在 `minillm/models/` 下创建模型目录
2. 实现模型类，继承通用的层（RMSNorm, MLP, Attention）
3. 在 `model_loader/loader.py` 的 `MODEL_REGISTRY` 中注册
4. config.json 的 `model_type` 字段用于选择模型类

## 注意事项

- PagedAttention 的 block_size 必须在 prefill 和 decode 阶段保持一致
- 使用 Triton 内核时，BLOCK_SIZE 必须是 2 的幂且 ≤ 128
- Continuous Batching 依赖于序列的 `is_finished()` 方法正确判断完成状态
- 服务器的 tokenizer 初始化必须处理好 EOS token 的默认值
