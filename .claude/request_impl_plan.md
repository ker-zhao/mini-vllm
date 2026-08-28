# Request & Sequence 数据抽象及基础生成逻辑实现计划

## 项目背景

基于交接文档 `/tmp/handoff_request_sequence_generation.md`，实现生产级的文本生成系统。项目已从 `Learn_AI_Infra` 独立出来，主模块名为 `minillm`。

### 当前项目状态

- ✅ 项目结构：独立的 miniLLM 项目
- ✅ 主模块：`minillm/`（不是 `mini_inference_engine/`）
- ✅ 模型实现：Qwen2ForCausalLM 完整实现，支持 forward
- ✅ 测试框架：pytest + pytest-cov + pytest-xdist
- ✅ 代码检查：ruff + mypy + pre-commit
- ✅ 8/8 Qwen forward 测试通过

### 代码风格规范

从现有代码观察到的规范：
1. 使用 Python 3.12+ 特性（`|` 类型联合、`type[X]` 等）
2. 使用 dataclass 定义数据类
3. 使用 typing 的现代语法（`Generator[...]`, `tuple[...]`）
4. 函数/方法有完整的 docstring（Google 风格）
5. 使用 pathlib.Path 处理路径（ruff PTH 规则）
6. 导入顺序：标准库 → 第三方库 → 本地模块
7. 行长度限制 100 字符
8. 无不必要的注释，只注释非显而易见的逻辑

## 实施计划

### Phase 1: 创建目录结构 (5分钟)

创建新的模块目录：

```
minillm/
├── generation/          # 新增：生成逻辑模块
│   ├── __init__.py
│   ├── request.py
│   ├── sequence.py
│   ├── sampler.py
│   └── generator.py
└── tokenizer/           # 新增：tokenizer 包装器
    ├── __init__.py
    └── tokenizer_wrapper.py

tests/
└── test_generation.py   # 新增：生成逻辑测试
```

### Phase 2: Request 抽象 (30分钟)

**文件**: `minillm/generation/request.py`

**设计要点**:
- 使用 `dataclass` 定义 `GenerationRequest`
- 支持文本和 token IDs 两种输入
- 灵活的采样参数（temperature, top_k, top_p）
- 自动生成 `request_id`（使用 uuid）
- 支持 `stop_tokens` 列表

**类定义**:
```python
@dataclass
class GenerationRequest:
    prompt: str
    prompt_token_ids: torch.Tensor | None = None
    max_tokens: int = 100
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    stop_tokens: list[int] | None = None
    request_id: str | None = None
```

**注意事项**:
- 类型注解使用 `|` 而不是 `Union`（符合 py312）
- 使用 `field(default_factory=list)` 处理可变默认值

### Phase 3: Sequence 抽象 (45分钟)

**文件**: `minillm/generation/sequence.py`

**设计要点**:
- 分离 `prompt_token_ids` 和 `generated_token_ids`
- 记录每个 token 的 log 概率
- 提供 `all_token_ids` 属性（prompt + generated）
- 完成状态追踪（`finished`, `finish_reason`）

**类定义**:
```python
@dataclass
class Sequence:
    request_id: str
    prompt_token_ids: torch.Tensor
    generated_token_ids: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    finished: bool = False
    finish_reason: str | None = None

    @property
    def all_token_ids(self) -> torch.Tensor: ...

    def add_token(self, token_id: int, logprob: float): ...
    def mark_finished(self, reason: str): ...
```

### Phase 4: 采样策略 (60分钟)

**文件**: `minillm/generation/sampler.py`

**需要实现的采样方法**:
1. `greedy_sample()` - 贪婪采样
2. `temperature_sample()` - 温度采样
3. `top_k_sample()` - Top-K 采样
4. `top_p_sample()` - Top-P (Nucleus) 采样
5. `sample()` - 统一接口

**类设计**:
```python
class Sampler:
    @staticmethod
    def greedy_sample(logits: torch.Tensor) -> int: ...

    @staticmethod
    def temperature_sample(logits: torch.Tensor, temperature: float) -> int: ...

    @staticmethod
    def top_k_sample(logits: torch.Tensor, k: int, temperature: float) -> int: ...

    @staticmethod
    def top_p_sample(logits: torch.Tensor, p: float, temperature: float) -> int: ...

    @staticmethod
    def sample(
        logits: torch.Tensor,
        temperature: float = 1.0,
        top_k: int = -1,
        top_p: float = 1.0,
    ) -> int: ...
```

**关键技术点**:
- Top-P 采样：排序 → 累积概率 → 过滤 → 重新归一化
- Temperature=0 等价于 greedy
- 使用 `torch.multinomial()` 进行采样

### Phase 5: 生成器主逻辑 (90分钟)

**文件**: `minillm/generation/generator.py`

**设计要点**:
- 自回归生成循环
- 支持多种停止条件（max_tokens, stop_token, eos）
- 记录 log 概率
- Verbose 模式便于调试
- 当前版本：无 KV cache（每次完整 forward）

**类设计**:
```python
class Generator:
    def __init__(self, model: BaseModel, device: str = "cpu"): ...

    def generate(
        self,
        request: GenerationRequest,
        verbose: bool = False,
    ) -> Sequence: ...

    def generate_batch(
        self,
        requests: list[GenerationRequest],
        verbose: bool = False,
    ) -> list[Sequence]: ...
```

**生成循环伪代码**:
```python
while not sequence.finished:
    # 1. 检查是否达到 max_tokens
    if num_generated >= max_tokens:
        break

    # 2. Forward pass（使用完整历史）
    logits = model(all_token_ids)

    # 3. 获取最后一个位置的 logits
    next_token_logits = logits[:, -1, :]

    # 4. 采样
    next_token = sampler.sample(next_token_logits, ...)

    # 5. 计算 log 概率
    logprob = log(softmax(logits)[next_token])

    # 6. 添加到序列
    sequence.add_token(next_token, logprob)

    # 7. 检查停止条件
    if next_token in stop_tokens:
        break
```

### Phase 6: Tokenizer 集成 (45分钟)

**文件**: `minillm/tokenizer/tokenizer_wrapper.py`

**设计要点**:
- 包装 HuggingFace `AutoTokenizer`
- 提供简洁的 encode/decode 接口
- 暴露特殊 tokens（bos, eos, pad）

**类设计**:
```python
class TokenizerWrapper:
    def __init__(self, model_path: str): ...

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]: ...

    def decode(
        self,
        token_ids: list[int] | int,
        skip_special_tokens: bool = True,
    ) -> str: ...

    def batch_encode(self, texts: list[str]) -> list[list[int]]: ...

    def batch_decode(self, batch_token_ids: list[list[int]]) -> list[str]: ...
```

**依赖项**:
需要在 `pyproject.toml` 添加 `transformers` 依赖

### Phase 7: 端到端测试 (60分钟)

**文件**: `tests/test_generation.py`

**测试用例**:
1. `test_greedy_generation()` - 贪婪采样生成
2. `test_temperature_sampling()` - 温度采样
3. `test_top_k_sampling()` - Top-K 采样
4. `test_top_p_sampling()` - Top-P 采样
5. `test_stop_token()` - 停止 token 功能
6. `test_max_tokens()` - 最大长度限制
7. `test_request_sequence_integration()` - Request/Sequence 集成
8. `test_logprobs_recording()` - Log 概率记录

**测试策略**:
- 使用 Qwen2.5-1.5B-Instruct 模型
- 标记为 `@pytest.mark.slow`（需要模型加载）
- 使用 fixture 共享模型实例
- 简单的 prompt，验证基础逻辑

### Phase 8: 模块导出和文档 (30分钟)

**需要更新的文件**:
1. `minillm/generation/__init__.py` - 导出公共接口
2. `minillm/tokenizer/__init__.py` - 导出 TokenizerWrapper
3. `minillm/__init__.py` - 导出新模块
4. `pyproject.toml` - 添加 `transformers` 依赖
5. `README.md` - 更新文档

## 技术决策

### 1. 为什么不实现 KV Cache？

**理由**:
- Week 10 的目标是**基础生成逻辑**
- KV Cache 是性能优化（Week 11）
- 先验证正确性，再优化性能
- 当前实现：每次 forward 使用完整序列

**后续优化**（Week 11）:
- 缓存过去的 Key/Value
- 只计算新 token
- 5-10x 速度提升

### 2. 为什么 Batch 生成是串行的？

**理由**:
- 真正的 batch 生成需要处理不同长度序列
- 需要 Continuous Batching（动态调整）
- Week 10 先实现单序列逻辑
- `generate_batch()` 当前是串行调用 `generate()`

### 3. 采样策略的优先级

**实现顺序**:
1. Greedy（最简单，用于测试）
2. Temperature（基础随机采样）
3. Top-K（限制候选集）
4. Top-P（动态候选集，最常用）

**策略选择逻辑**:
```python
if temperature == 0:
    return greedy
elif top_k > 0:
    return top_k_sample
elif top_p < 1.0:
    return top_p_sample
else:
    return temperature_sample
```

## 代码检查规范适配

### Ruff 规则审查

当前 ruff 配置较为严格，可能需要调整的规则：

1. **保留的规则**（合理）:
   - E/W: pycodestyle（代码风格）
   - F: pyflakes（语法错误）
   - I: isort（导入排序）
   - UP: pyupgrade（现代语法）
   - PTH: 使用 pathlib

2. **可能冲突的规则**:
   - `RET`: flake8-return（可能对早期 return 有意见）
   - `SIM`: flake8-simplify（可能建议过度简化）
   - `PIE`: flake8-pie（可能有误报）

**策略**: 先按规范写，遇到不合理的规则再调整配置

### Mypy 配置

当前是宽松模式（`disallow_untyped_defs = false`），适合 PyTorch 项目。

**我们的类型注解策略**:
- 公共接口：完整类型注解
- 内部方法：可以省略显而易见的类型
- 复杂类型：使用类型别名简化

## 验收标准

### 必须达到（P0）

- [x] Request 和 Sequence 类设计合理
- [x] 实现 4 种采样方法（Greedy, Temperature, Top-K, Top-P）
- [x] 完整的自回归生成循环
- [x] Tokenizer 集成
- [x] 能够生成连贯的文本（10-20 tokens）
- [x] 所有测试通过
- [x] 通过 ruff + mypy 检查

### 期望达到（P1）

- [x] 代码模块化清晰
- [x] 支持多种停止条件
- [x] 记录 log 概率
- [x] Verbose 模式
- [x] 完整的 docstring

### 可选（P2）

- [ ] 性能基准测试
- [ ] 更多采样策略（beam search）
- [ ] 流式生成接口

## 风险和注意事项

### 1. 依赖管理

**风险**: 添加 `transformers` 依赖较大（~500MB）

**缓解**:
- 使用 `uv` 管理依赖，速度快
- 只在需要 tokenizer 时导入

### 2. 测试时间

**风险**: 模型加载慢，测试运行时间长

**缓解**:
- 使用 `@pytest.mark.slow` 标记
- 使用 fixture 共享模型实例
- 可以用 `-m "not slow"` 跳过

### 3. 内存占用

**风险**: Qwen2.5-1.5B 模型占用 ~7GB 内存

**缓解**:
- 使用 CPU 推理（已有）
- 测试后释放模型
- 使用 `torch.cuda.empty_cache()`

### 4. 代码检查规则

**风险**: 严格的规则可能阻碍提交

**策略**:
- 优先符合规则
- 不合理规则修改配置（记录原因）
- 不要强行适配（如不合理的简化）

## 时间估算

| Phase | 任务 | 预计时间 | 优先级 |
|-------|------|----------|--------|
| 1 | 创建目录结构 | 5分钟 | P0 |
| 2 | Request 抽象 | 30分钟 | P0 |
| 3 | Sequence 抽象 | 45分钟 | P0 |
| 4 | 采样策略 | 60分钟 | P0 |
| 5 | 生成器主逻辑 | 90分钟 | P0 |
| 6 | Tokenizer 集成 | 45分钟 | P0 |
| 7 | 端到端测试 | 60分钟 | P0 |
| 8 | 模块导出和文档 | 30分钟 | P1 |

**总计**: ~6小时（P0 任务）

## 下一步（Week 11）

当前实现完成后，Week 11 的优化方向：

1. **KV Cache**: 缓存过去的 K/V，只计算新 token
2. **Batch 生成**: 真正的并行 batch 处理
3. **Continuous Batching**: 动态调整 batch
4. **Flash Attention**: 降低内存占用
5. **推理优化**: int8 量化、kernel fusion

## 参考资源

### 代码参考
- vLLM: `/tmp/vllm/vllm/core/scheduler.py`
- HuggingFace Transformers: `generation.utils.py`

### 已有实现
- 模型: `/home/ker/code/models/Qwen2.5-1.5B-Instruct`
- Qwen2 实现: `minillm/models/qwen2.py`
- Forward 测试: `tests/test_qwen_forward.py`

## 实施顺序

建议按以下顺序实施（最小可测试单元）：

1. **阶段 1**（可测试）: Request + Sequence + 基础测试
   - 创建数据结构
   - 简单的单元测试

2. **阶段 2**（可测试）: Sampler + 测试
   - 实现所有采样方法
   - 独立测试采样逻辑

3. **阶段 3**（可测试）: Generator（greedy only）
   - 最简单的贪婪生成
   - 端到端测试

4. **阶段 4**（完整）: 完整 Generator + Tokenizer
   - 集成所有采样策略
   - Tokenizer 包装
   - 完整测试套件

每个阶段完成后运行测试，确保无回归。
