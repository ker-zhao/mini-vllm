# Scheduler 和 Continuous Batching 使用指南

本文档介绍如何使用 miniLLM 的 Scheduler 和 Continuous Batching 功能。

## 架构概览

```
┌─────────────────────────────────────────┐
│            Engine (高级API)              │
│  - 简化的生成接口                        │
│  - 支持单请求、批量、流式生成            │
└─────────────────┬───────────────────────┘
                  │
┌─────────────────▼───────────────────────┐
│           Scheduler                      │
│  - 请求队列管理（FIFO/优先级）          │
│  - 调度决策（资源约束）                  │
│  - Continuous Batching 逻辑             │
└─────────────────┬───────────────────────┘
                  │
┌─────────────────▼───────────────────────┐
│         ModelRunner                      │
│  - 批量输入准备                         │
│  - 模型前向传播                         │
│  - 批量采样                             │
└─────────────────┬───────────────────────┘
                  │
┌─────────────────▼───────────────────────┐
│           Model                          │
│  - 语言模型                             │
└─────────────────────────────────────────┘
```

## 快速开始

### 1. 使用 Engine (推荐)

Engine 提供了最简单的 API，适合大多数场景：

```python
from minillm import load_model, Engine, GenerationRequest, SchedulerConfig
from minillm.tokenizer import TokenizerWrapper

# 加载模型和 tokenizer
model = load_model("path/to/model", device="cuda")
tokenizer = TokenizerWrapper("path/to/model")

# 创建配置
config = SchedulerConfig(
    max_num_seqs=8,           # 最大并发序列数
    max_num_batched_tokens=2048,  # 单批次最大 token 数
    max_model_len=2048,       # 模型最大长度
    policy="fcfs",            # 调度策略：fcfs 或 priority
)

# 创建 Engine
engine = Engine(model, config, device="cuda")

# 单个请求生成
prompt = "Hello, how are you?"
prompt_ids = tokenizer.encode(prompt)

request = GenerationRequest(
    prompt=prompt,
    prompt_token_ids=prompt_ids,
    max_tokens=50,
    temperature=0.7,
    stop_sequences=[[tokenizer.eos_token_id]],
)

sequence = engine.generate(request)
output_text = tokenizer.decode(sequence.generated_token_ids)
print(f"Generated: {output_text}")
```

### 2. 批量生成

```python
# 创建多个请求
prompts = [
    "What is the capital of France?",
    "Explain quantum computing in simple terms.",
    "Write a haiku about programming.",
]

requests = []
for prompt in prompts:
    prompt_ids = tokenizer.encode(prompt)
    request = GenerationRequest(
        prompt=prompt,
        prompt_token_ids=prompt_ids,
        max_tokens=50,
    )
    requests.append(request)

# 批量生成（使用 continuous batching）
sequences = engine.generate_batch(requests)

# 输出结果
for prompt, sequence in zip(prompts, sequences):
    output = tokenizer.decode(sequence.generated_token_ids)
    print(f"Prompt: {prompt}")
    print(f"Output: {output}\n")
```

### 3. 流式生成

```python
request = GenerationRequest(
    prompt="Once upon a time",
    prompt_token_ids=tokenizer.encode("Once upon a time"),
    max_tokens=100,
)

print("Streaming output: ", end="")
for token_id, logprob in engine.generate_stream(request):
    token_text = tokenizer.decode([token_id])
    print(token_text, end="", flush=True)
print()
```

## 高级用法

### 1. 直接使用 Scheduler + ModelRunner

如果需要更细粒度的控制：

```python
from minillm import Scheduler, SchedulerConfig, ModelRunner
from minillm.generation import GenerationRequest

# 创建组件
scheduler = Scheduler(SchedulerConfig())
model_runner = ModelRunner(model, device="cuda")

# 添加请求
request = GenerationRequest(...)
scheduler.add_request(request)

# 生成循环
while scheduler.has_unfinished_requests():
    # 调度
    sched_output = scheduler.schedule()

    if sched_output.is_empty:
        break

    # 准备序列
    running_sequences = {
        req_id: seq
        for req_id, (req, seq) in scheduler.running.items()
    }

    # 执行模型
    model_output = model_runner.execute_model(
        sched_output,
        running_sequences
    )

    # 更新状态
    finished = scheduler.update_from_output(
        sched_output,
        model_output
    )

    # 处理完成的请求
    for seq in finished:
        print(f"Request {seq.request_id} finished")
```

### 2. 优先级调度

```python
from minillm import SchedulingPolicy

config = SchedulerConfig(
    max_num_seqs=4,
    policy=SchedulingPolicy.PRIORITY,
)

engine = Engine(model, config, device="cuda")

# 创建不同优先级的请求
high_priority = GenerationRequest(
    prompt="Urgent task",
    prompt_token_ids=...,
    priority=1,  # 数字越小优先级越高
)

low_priority = GenerationRequest(
    prompt="Background task",
    prompt_token_ids=...,
    priority=10,
)

# 高优先级请求会先被调度
engine.generate_batch([low_priority, high_priority])
```

### 3. 中止请求

```python
# 启动生成
request = GenerationRequest(...)
scheduler.add_request(request)

# 在生成过程中中止
engine.abort_request(request.request_id)
```

### 4. 监控统计信息

```python
stats = engine.get_stats()
print(f"Waiting: {stats['num_waiting']}")
print(f"Running: {stats['num_running']}")
print(f"Finished: {stats['num_finished']}")
```

## Continuous Batching 特性

### 什么是 Continuous Batching？

传统批处理：必须等待批次中所有请求都完成后才能处理新请求。

Continuous Batching：
- ✅ 请求可以在任何时候加入批次
- ✅ 完成的请求立即从批次移除
- ✅ 新请求可以立即填补空位
- ✅ 提高吞吐量和资源利用率

### 示例：动态添加请求

```python
import threading
import time

engine = Engine(model, config, device="cuda")

def add_request_later():
    """2 秒后添加新请求"""
    time.sleep(2)
    new_request = GenerationRequest(...)
    scheduler.add_request(new_request)
    print("Added new request during generation!")

# 启动后台线程
thread = threading.Thread(target=add_request_later)
thread.start()

# 开始生成（会自动处理新添加的请求）
requests = [GenerationRequest(...) for _ in range(5)]
sequences = engine.generate_batch(requests)

thread.join()
```

## 配置参数说明

### SchedulerConfig

```python
@dataclass
class SchedulerConfig:
    max_num_seqs: int = 256
    # 最大并发序列数
    # 影响：更大 = 更高吞吐量，但需要更多内存

    max_num_batched_tokens: int = 2048
    # 单批次最大 token 数（prefill + decode）
    # 影响：更大 = 更好的批处理效率，但可能增加延迟

    max_model_len: int = 2048
    # 模型支持的最大序列长度
    # 必须与模型配置一致

    policy: SchedulingPolicy = SchedulingPolicy.FCFS
    # 调度策略：
    # - FCFS: 先来先服务（公平）
    # - PRIORITY: 优先级调度（支持紧急任务）
```

## 性能优化建议

### 1. 选择合适的 max_num_seqs

```python
# GPU 内存充足：增大并发数
config = SchedulerConfig(max_num_seqs=32)

# GPU 内存受限：减小并发数
config = SchedulerConfig(max_num_seqs=8)
```

### 2. 调整 max_num_batched_tokens

```python
# 优化吞吐量（可接受较高延迟）
config = SchedulerConfig(max_num_batched_tokens=4096)

# 优化延迟（牺牲部分吞吐量）
config = SchedulerConfig(max_num_batched_tokens=1024)
```

### 3. 使用优先级调度处理混合工作负载

```python
# 实时服务 + 批处理任务
config = SchedulerConfig(policy=SchedulingPolicy.PRIORITY)

# 实时请求：高优先级
realtime_req = GenerationRequest(..., priority=1)

# 批处理任务：低优先级
batch_req = GenerationRequest(..., priority=10)
```

## 与原有 Generator 的对比

### Generator (简单场景)

```python
from minillm import Generator

generator = Generator(model, device="cuda")
sequence = generator.generate(request)
```

**适用场景：**
- 单请求处理
- 简单原型开发
- 不需要并发

### Engine (生产场景)

```python
from minillm import Engine

engine = Engine(model, config, device="cuda")
sequences = engine.generate_batch(requests)
```

**适用场景：**
- 多请求并发处理
- 需要高吞吐量
- 生产部署
- 支持流式输出
- 动态请求管理

## 限制和未来改进

### 当前限制

1. **KV Cache 管理**：简化版，每个序列独立持有 KV Cache
2. **批处理**：Decode 阶段的批处理受限于序列独立的 KV Cache
3. **Prefill Chunking**：暂不支持分块 Prefill

### 未来改进方向

1. **PagedAttention**：支持分页的 KV Cache 管理
2. **BlockManager**：高效的内存块管理和共享
3. **Chunked Prefill**：降低长 prompt 的首 token 延迟
4. **投机采样**：Speculative Decoding
5. **前缀缓存**：共享公共前缀的 KV Cache

### 接口设计已预留扩展性

```python
# ModelRunnerOutput 已预留 kv_caches 字段
# 未来可以轻松集成 BlockManager

@dataclass
class ModelRunnerOutput:
    sampled_token_ids: dict[str, int]
    logprobs: dict[str, float]
    kv_caches: dict[str, ...] | None  # 灵活的 KV Cache 接口
```

## 故障排查

### 1. 内存不足

```
RuntimeError: CUDA out of memory
```

**解决方案：**
- 减小 `max_num_seqs`
- 减小 `max_num_batched_tokens`
- 使用更小的模型

### 2. 请求卡住不处理

**检查：**
```python
stats = engine.get_stats()
print(stats)  # 查看各队列状态
```

**可能原因：**
- 所有请求都被 `max_num_seqs` 限制
- Token 预算不足

### 3. 生成质量问题

**注意：** Scheduler 和 ModelRunner 不影响生成质量，检查：
- 采样参数（temperature, top_p, top_k）
- 模型本身的质量
- Tokenizer 配置

## 示例：完整的服务端应用

```python
from minillm import load_model, Engine, SchedulerConfig
from minillm.tokenizer import TokenizerWrapper
from minillm.generation import GenerationRequest
import torch

class InferenceService:
    def __init__(self, model_path: str, device: str = "cuda"):
        self.model = load_model(model_path, device=device)
        self.tokenizer = TokenizerWrapper(model_path)

        config = SchedulerConfig(
            max_num_seqs=16,
            max_num_batched_tokens=2048,
            policy="fcfs",
        )

        self.engine = Engine(self.model, config, device=device)

    def generate(self, prompt: str, max_tokens: int = 50) -> str:
        """生成文本"""
        prompt_ids = torch.tensor(self.tokenizer.encode(prompt))

        request = GenerationRequest(
            prompt=prompt,
            prompt_token_ids=prompt_ids,
            max_tokens=max_tokens,
            temperature=0.7,
            stop_sequences=[[self.tokenizer.eos_token_id]],
        )

        sequence = self.engine.generate(request)
        return self.tokenizer.decode(sequence.generated_token_ids)

    def generate_batch(self, prompts: list[str], max_tokens: int = 50) -> list[str]:
        """批量生成"""
        requests = []
        for prompt in prompts:
            prompt_ids = torch.tensor(self.tokenizer.encode(prompt))
            request = GenerationRequest(
                prompt=prompt,
                prompt_token_ids=prompt_ids,
                max_tokens=max_tokens,
                temperature=0.7,
            )
            requests.append(request)

        sequences = self.engine.generate_batch(requests)
        return [
            self.tokenizer.decode(seq.generated_token_ids)
            for seq in sequences
        ]

# 使用
service = InferenceService("path/to/model")

# 单个请求
output = service.generate("Hello, world!")
print(output)

# 批量请求
outputs = service.generate_batch([
    "What is AI?",
    "Explain machine learning.",
    "Tell me a joke.",
])
for out in outputs:
    print(out)
```

## 总结

- ✅ **Engine**: 推荐用于大多数场景，提供简单易用的 API
- ✅ **Continuous Batching**: 自动实现，无需手动管理
- ✅ **测试驱动**: 74 个单元测试和集成测试确保质量
- ✅ **可扩展**: 接口设计已为 PagedAttention 和 BlockManager 预留空间
- ✅ **生产就绪**: 支持流式、批量、优先级、中止等高级特性

下一步可以基于此实现 HTTP 服务接口！
