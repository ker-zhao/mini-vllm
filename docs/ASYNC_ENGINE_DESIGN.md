# 异步推理引擎设计方案

## 问题分析

### 当前架构的问题

1. **线程不安全**：多个线程同时调用 `Engine.generate()`，导致：
   - 多个线程同时修改 `Scheduler` 的状态（`waiting`、`running`、`finished`）
   - 多个线程同时调用 `ModelRunner.execute_model()`，GPU 状态混乱
   - 竞态条件导致某些请求处理失败

2. **性能低效**：
   - 每个 HTTP 请求在自己的线程中执行完整的生成循环
   - 多个线程串行调用模型推理，无法充分利用 Continuous Batching
   - 大量重复的 `schedule()` 调用

3. **架构不合理**：
   - 外部调用者直接控制推理循环（`while scheduler.has_unfinished_requests()`）
   - Engine 既负责调度又负责执行，职责不清晰
   - 无法实现真正的异步处理

### 正确的架构应该是什么样的

```
┌─────────────────────────────────────────────────────────────┐
│  HTTP 线程 1, 2, 3...                                        │
│  只负责：提交请求 + 等待结果                                   │
└─────────────┬───────────────────────────────────────────────┘
              │ submit_request(request)
              ▼
┌─────────────────────────────────────────────────────────────┐
│  请求队列 (thread-safe Queue)                                │
└─────────────┬───────────────────────────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────────────────────────┐
│  后台工作线程 (单线程，独占 Engine)                            │
│  负责：                                                       │
│  1. 从队列取出请求                                            │
│  2. 调用 scheduler.add_request()                             │
│  3. 执行统一的生成循环                                         │
│  4. 将结果写入 Future/Event                                   │
└─────────────────────────────────────────────────────────────┘
              │
              ▼ 结果通过 Future 返回
┌─────────────────────────────────────────────────────────────┐
│  HTTP 线程获得结果，返回给客户端                               │
└─────────────────────────────────────────────────────────────┘
```

## 设计方案

### 核心组件

#### 1. AsyncEngine（新增）

**职责**：
- 管理后台工作线程
- 提供线程安全的请求提交接口
- 协调请求队列和结果返回

**接口**：
```python
class AsyncEngine:
    def __init__(self, engine: Engine, tokenizer: TokenizerWrapper):
        """初始化异步引擎"""

    def start(self):
        """启动后台工作线程"""

    def stop(self):
        """停止后台工作线程"""

    def submit_request(self, request: GenerationRequest) -> Future[Sequence]:
        """提交请求，返回 Future"""

    def submit_stream_request(self, request: GenerationRequest) -> Iterator[tuple[int, float]]:
        """提交流式请求，返回生成器"""
```

#### 2. 请求包装器（新增）

```python
@dataclass
class PendingRequest:
    """待处理请求的包装"""
    request: GenerationRequest
    result_future: Future[Sequence]  # 用于非流式
    result_queue: Queue | None = None  # 用于流式
    is_stream: bool = False
```

#### 3. 后台工作线程的核心循环

```python
def _background_loop(self):
    """
    后台工作线程的主循环

    关键点：
    1. 单线程独占 Engine，保证线程安全
    2. 统一的生成循环，最大化 Continuous Batching 效率
    3. 处理所有进行中的请求，而不是单个请求
    """
    while not self._shutdown:
        # 1. 从队列取出新请求（非阻塞）
        self._process_new_requests()

        # 2. 如果有待处理的请求，执行一步生成
        if self._has_pending_requests():
            self._step()
        else:
            # 没有请求时短暂休眠，避免空转
            time.sleep(0.001)

    def _step(self):
        """执行一步统一的生成"""
        # 调度
        sched_output = self.engine.scheduler.schedule()

        if sched_output.is_empty:
            return

        # 准备序列
        running_sequences = {
            req_id: seq
            for req_id, (req, seq) in self.engine.scheduler.running.items()
        }

        # 执行模型（关键：只执行一次，处理所有请求的批次）
        model_output = self.engine.model_runner.execute_model(
            sched_output, running_sequences
        )

        # 更新状态
        finished = self.engine.scheduler.update_from_output(
            sched_output, model_output
        )

        # 处理完成的请求
        for seq in finished:
            self._handle_finished_sequence(seq)

        # 处理流式请求的增量输出
        self._handle_stream_outputs(model_output)
```

### 修改的组件

#### 1. InferenceService

**修改**：
- 将 `Engine` 替换为 `AsyncEngine`
- `generate()` 方法改为提交请求并等待 Future
- `generate_stream()` 方法改为提交流式请求并迭代队列
- 移除直接调用 `engine.generate()` 的代码

**新接口**：
```python
class InferenceService:
    def __init__(self, ...):
        # 创建 Engine
        engine = Engine(...)

        # 包装为 AsyncEngine
        self.async_engine = AsyncEngine(engine, tokenizer)
        self.async_engine.start()  # 启动后台线程

    def generate(self, prompt, ...) -> dict:
        """提交请求并等待结果"""
        # 1. 创建请求
        request = GenerationRequest(...)

        # 2. 提交到异步引擎
        future = self.async_engine.submit_request(request)

        # 3. 等待结果（阻塞当前 HTTP 线程，但不影响其他请求）
        sequence = future.result(timeout=60)

        # 4. 构建响应
        return {...}

    def generate_stream(self, prompt, ...) -> Iterator[dict]:
        """提交流式请求"""
        request = GenerationRequest(...)

        # 返回生成器，从队列读取增量结果
        for token_id, logprob in self.async_engine.submit_stream_request(request):
            yield {...}
```

#### 2. Engine（保持不变）

**不需要修改**：
- Engine 本身不需要知道异步逻辑
- 只被单个后台线程调用，天然线程安全
- 保持原有的 `generate()`、`generate_stream()` 等方法

#### 3. Scheduler 和 ModelRunner（保持不变）

**不需要修改**：
- 只被后台线程调用，无需加锁
- 保持现有逻辑

## 实现步骤

### Phase 1: 创建 AsyncEngine 基础框架

**文件**：`minillm/async_engine.py`

1. 实现 `PendingRequest` 数据类
2. 实现 `AsyncEngine` 基本结构
3. 实现后台线程的启动/停止
4. 实现基本的请求提交和结果返回（非流式）

**测试**：
- 单元测试：测试 AsyncEngine 的基本功能
- 简单的端到端测试：提交单个请求

### Phase 2: 实现统一的生成循环

**关键点**：
- 实现 `_background_loop()` 的核心逻辑
- 处理多个并发请求
- 正确处理请求完成

**测试**：
- 测试多个并发请求
- 测试 Continuous Batching 是否正常工作

### Phase 3: 实现流式支持

**关键点**：
- 使用 `Queue` 传递增量 token
- 在 `_step()` 中将每个 token 放入对应请求的队列
- 生成器从队列读取

**测试**：
- 测试流式生成
- 测试流式 + 非流式混合

### Phase 4: 集成到 InferenceService

**文件**：`minillm/service/inference_service.py`

1. 修改 `__init__()` 创建 AsyncEngine
2. 修改 `generate()` 使用 Future
3. 修改 `generate_stream()` 使用 Queue
4. 修改 `generate_batch()`（批量提交多个请求）
5. 添加优雅关闭逻辑

**测试**：
- 运行现有的所有 HTTP 集成测试
- 确保 `test_concurrent_requests` 通过

### Phase 5: 错误处理和边界情况

1. 超时处理
2. 请求取消（`abort_request`）
3. 后台线程异常处理
4. 优雅关闭时的请求清理

**测试**：
- 测试各种错误场景
- 测试取消请求
- 测试服务关闭

### Phase 6: 性能优化和监控

1. 添加性能指标（队列长度、处理延迟等）
2. 调整队列大小和超时参数
3. 基准测试和性能对比

## 关键技术细节

### 1. 线程安全的请求队列

```python
from queue import Queue
from threading import Thread

# 使用标准库的 Queue，天然线程安全
self._request_queue = Queue(maxsize=100)
```

### 2. Future 用于结果返回

```python
from concurrent.futures import Future

# 非流式：使用 Future
future = Future()
pending_request = PendingRequest(request, future, is_stream=False)
self._request_queue.put(pending_request)
return future  # HTTP 线程阻塞在 future.result()

# 后台线程完成后
future.set_result(sequence)
```

### 3. Queue 用于流式传输

```python
# 流式：使用 Queue
result_queue = Queue()
pending_request = PendingRequest(request, None, result_queue, is_stream=True)
self._request_queue.put(pending_request)

# 返回生成器
def stream_generator():
    while True:
        item = result_queue.get()
        if item is None:  # 结束标记
            break
        yield item

return stream_generator()

# 后台线程在每个 token 时
result_queue.put((token_id, logprob))
# 完成时
result_queue.put(None)
```

### 4. 统一循环的核心优化

**当前问题**：
```python
# 每个 HTTP 线程都执行这个循环
while scheduler.has_unfinished_requests():
    schedule()
    execute_model()  # 每个线程单独调用，无法批量
    update()
```

**改进后**：
```python
# 只有后台线程执行这个循环
while True:
    # 一次 schedule() 调度所有请求
    # 一次 execute_model() 处理所有请求的批次
    # 真正的 Continuous Batching
```

### 5. 请求追踪

```python
# 维护请求 ID 到 PendingRequest 的映射
self._pending_requests: dict[str, PendingRequest] = {}

# 在完成时查找并通知
def _handle_finished_sequence(self, seq):
    pending = self._pending_requests.pop(seq.request_id)
    if pending.is_stream:
        pending.result_queue.put(None)  # 结束标记
    else:
        pending.result_future.set_result(seq)
```

## 向后兼容性

### 保留同步 API（如果需要）

可以在 Engine 中保留原有的同步方法，供非服务器场景使用：
- 命令行工具
- 简单脚本
- 单元测试

AsyncEngine 作为可选的高级封装。

### 渐进式迁移

1. 先创建 AsyncEngine，与 Engine 并存
2. 新代码使用 AsyncEngine
3. 逐步迁移旧代码
4. 最终决定是否废弃同步 API

## 预期效果

### 1. 并发安全
- ✅ 多个 HTTP 线程可以安全地并发提交请求
- ✅ 不会出现竞态条件
- ✅ `test_concurrent_requests` 稳定通过

### 2. 性能提升
- ✅ 真正的 Continuous Batching：多个请求在同一批次中处理
- ✅ 减少重复的 schedule 调用
- ✅ GPU 利用率提升

### 3. 架构清晰
- ✅ 职责分离：HTTP 线程只负责提交，后台线程负责执行
- ✅ 易于扩展：可以轻松添加优先级、配额等功能
- ✅ 易于监控：集中的请求处理点

## 风险和挑战

### 1. 复杂度增加
- 异步编程增加了代码复杂度
- 需要仔细处理线程同步和生命周期

**缓解**：
- 详细的文档和注释
- 充分的单元测试和集成测试

### 2. 调试难度
- 多线程问题难以重现和调试

**缓解**：
- 完善的日志记录
- 请求追踪和 tracing
- 使用 thread-safe 的数据结构

### 3. 行为变化
- 请求处理顺序可能发生变化
- 错误处理方式不同

**缓解**：
- 保持 API 兼容性
- 详细的测试覆盖

## 测试策略

### 单元测试
- `test_async_engine_basic.py`: 基本功能
- `test_async_engine_stream.py`: 流式功能
- `test_async_engine_concurrent.py`: 并发场景

### 集成测试
- 所有现有的 HTTP 测试应该继续通过
- 特别关注 `test_concurrent_requests`

### 性能测试
- 基准测试：对比改造前后的吞吐量和延迟
- 压力测试：测试高并发场景

## 时间估算

- Phase 1: 创建基础框架 - 2-3 小时
- Phase 2: 统一生成循环 - 2-3 小时
- Phase 3: 流式支持 - 2-3 小时
- Phase 4: 集成到 InferenceService - 1-2 小时
- Phase 5: 错误处理 - 2-3 小时
- Phase 6: 测试和优化 - 2-3 小时

**总计**：约 11-17 小时（1-2 个工作日）

## 下一步

等待确认此设计方案，然后开始实施 Phase 1。
