# AsyncEngine 并发测试失败 - 修复方案

## 问题核心

后台线程的 `scheduler.schedule()` 可能持续返回空结果，导致请求永远不被处理，Future 超时。

**不应该掩盖问题，而是要找到为什么 `schedule()` 返回空，并修复根本原因。**

## 修复方案

### 阶段 1：诊断 - 找出根本原因

#### 1.1 增强 Scheduler.schedule() 的日志

**目标：** 搞清楚为什么不调度请求

**修改文件：** `minillm/scheduler/scheduler.py`

在 `schedule()` 方法中添加详细日志：

```python
def schedule(self) -> SchedulerOutput:
    """执行调度决策"""
    scheduled_requests = []
    num_prefill_tokens = 0
    num_decode_tokens = 0
    ignored_requests = []

    logger.debug(
        f"[Schedule] Start - waiting={len(self.waiting)}, running={len(self.running)}"
    )

    # 1. 首先调度所有 running 请求
    for request_id, (request, sequence) in list(self.running.items()):
        # ... 现有逻辑 ...

    # 2. 尝试从 waiting 队列调度新请求
    while self.waiting:
        if len(scheduled_requests) >= self.config.max_num_seqs:
            logger.debug(f"[Schedule] Reached max_num_seqs={self.config.max_num_seqs}")
            break

        request = self.waiting[0]
        num_prompt_tokens = len(request.prompt_token_ids)

        # 检查 token 限制
        if num_prefill_tokens + num_prompt_tokens > self.config.max_num_batched_tokens:
            logger.warning(
                f"[Schedule] Cannot schedule request {request.request_id}: "
                f"would exceed max_num_batched_tokens "
                f"(current={num_prefill_tokens}, need={num_prompt_tokens}, "
                f"limit={self.config.max_num_batched_tokens})"
            )
            ignored_requests.append(request)
            break

        # 检查 blocks（如果启用 PagedAttention）
        if self.config.enable_paged_attention:
            blocks_needed = self._calculate_blocks_needed(request)
            blocks_available = len(self.block_manager.free_blocks)

            if blocks_needed > blocks_available:
                logger.warning(
                    f"[Schedule] Cannot schedule request {request.request_id}: "
                    f"insufficient blocks (need={blocks_needed}, available={blocks_available})"
                )
                ignored_requests.append(request)
                break

        # 可以调度
        self.waiting.popleft()
        # ... 现有调度逻辑 ...

    logger.debug(
        f"[Schedule] End - scheduled={len(scheduled_requests)}, "
        f"ignored={len(ignored_requests)}, still_waiting={len(self.waiting)}"
    )

    return SchedulerOutput(...)
```

#### 1.2 增强 AsyncEngine._step() 的日志

**修改文件：** `minillm/async_engine.py`

```python
def _step(self) -> None:
    """执行一步统一的生成"""
    logger.debug(
        f"[AsyncEngine._step] Before schedule - "
        f"pending_requests={len(self._pending_requests)}, "
        f"waiting={len(self.engine.scheduler.waiting)}, "
        f"running={len(self.engine.scheduler.running)}"
    )

    # 调度
    sched_output = self.engine.scheduler.schedule()

    if sched_output.is_empty:
        logger.error(
            f"[AsyncEngine._step] Scheduler returned EMPTY output! "
            f"This should not happen if has_unfinished_requests() is True. "
            f"waiting={len(self.engine.scheduler.waiting)}, "
            f"running={len(self.engine.scheduler.running)}, "
            f"pending_requests={len(self._pending_requests)}"
        )
        return

    logger.debug(
        f"[AsyncEngine._step] Scheduled {len(sched_output.scheduled_requests)} requests"
    )

    # 执行模型...
```

#### 1.3 运行测试，收集日志

```bash
# 运行失败的测试，输出详细日志
pytest tests/test_http_integration.py::TestAPIAdvanced::test_concurrent_requests -v -s --log-cli-level=DEBUG 2>&1 | tee async_debug.log
```

### 阶段 2：根据诊断结果修复

根据日志输出，可能有以下几种情况：

#### 情况 A：max_num_batched_tokens 不足

**日志特征：**
```
[Schedule] Cannot schedule request: would exceed max_num_batched_tokens
```

**根本原因：**
- 单个 prompt 的 token 数超过了 `max_num_batched_tokens`
- 或者并发请求的总 token 数超过限制

**修复方案：**

1. **调整配置** - 在 `conftest.py` 中增加限制
```python
scheduler_config = SchedulerConfig(
    max_num_seqs=8,
    max_model_len=2048,
    max_num_batched_tokens=4096,  # 增加到 4096
    ...
)
```

2. **修复 Scheduler 逻辑** - 如果单个请求就超过限制，应该特殊处理
```python
# 在 scheduler.py 中
if num_prompt_tokens > self.config.max_num_batched_tokens:
    # 单个请求就超过限制，但仍然要处理（独占批次）
    logger.warning(
        f"Request {request.request_id} requires {num_prompt_tokens} tokens, "
        f"exceeds max_num_batched_tokens={self.config.max_num_batched_tokens}, "
        f"will process alone"
    )
    # 清空当前批次，单独处理这个请求
    if len(scheduled_requests) == 0:
        # 允许这个请求独占批次
        pass  # 继续调度
    else:
        # 已有其他请求，下一轮处理
        break
```

#### 情况 B：BlockManager blocks 不足

**日志特征：**
```
[Schedule] Cannot schedule request: insufficient blocks
```

**根本原因：**
- GPU 内存不足，无法分配足够的 KV cache blocks
- 或者前面的请求没有正确释放 blocks

**修复方案：**

1. **增加 blocks 数量**
```python
scheduler_config = SchedulerConfig(
    num_gpu_blocks=512,  # 增加 blocks
    ...
)
```

2. **检查 blocks 释放逻辑** - 确保请求完成时释放 blocks
```python
# 在 scheduler.py 的 update_from_output() 中
for seq in finished_sequences:
    if self.config.enable_paged_attention and seq.block_table is not None:
        logger.debug(f"Freeing {len(seq.block_table.block_ids)} blocks for {seq.request_id}")
        self.block_manager.free(seq.block_table.block_ids)
```

3. **暂时禁用 PagedAttention 测试**
```python
# 在 conftest.py 中
scheduler_config = SchedulerConfig(
    enable_paged_attention=False,  # 暂时禁用，排除这个因素
    ...
)
```

#### 情况 C：max_num_seqs 限制

**日志特征：**
```
[Schedule] Reached max_num_seqs=8
```

**根本原因：**
- 已有 8 个请求在 running，无法接受新请求
- 但这些 running 请求可能卡住了

**修复方案：**

检查 `running` 请求的状态，确保它们会正常完成：
```python
# 在 AsyncEngine._step() 中添加检查
running_ids = list(self.engine.scheduler.running.keys())
if len(running_ids) > 0:
    logger.debug(f"[AsyncEngine._step] Running requests: {running_ids}")
    for req_id in running_ids:
        _, seq = self.engine.scheduler.running[req_id]
        logger.debug(
            f"  {req_id}: generated={seq.num_generated_tokens}, "
            f"finished={seq.finished}, max={seq.max_tokens}"
        )
```

#### 情况 D：Scheduler 状态异常

**日志特征：**
```
waiting=3, running=0
但 schedule() 仍返回空
```

**根本原因：**
- Scheduler 的内部状态不一致
- 可能是 pytest fixture 的清理问题

**修复方案：**

1. **改进 fixture 清理**
```python
# 在 conftest.py 中
@pytest.fixture(scope="function")  # 改为 function scope，每个测试独立
def http_test_client(request):
    # ... 创建 ...

    yield client

    # 清理
    service = get_inference_service()
    service.shutdown()

    # 重置全局状态
    # ... 如果有全局变量，也要重置 ...
```

2. **添加 Scheduler 状态重置方法**
```python
# 在 scheduler.py 中
def reset(self):
    """重置调度器状态"""
    self.waiting.clear()
    self.running.clear()
    self.finished.clear()
    if self.block_manager:
        # 重置 BlockManager
        self.block_manager.reset()
```

### 阶段 3：验证修复

修复后运行完整测试套件：

```bash
# 1. 运行失败的测试
pytest tests/test_http_integration.py::TestAPIAdvanced::test_concurrent_requests -v

# 2. 运行整个测试套件
pytest tests/test_http_integration.py -v

# 3. 运行多次，确保稳定
for i in {1..5}; do
    echo "Run $i"
    pytest tests/test_http_integration.py::TestAPIAdvanced::test_concurrent_requests -v
done
```

## 实施顺序

1. **第一步：增强日志**（30 分钟）
   - 修改 `scheduler.py` 添加详细日志
   - 修改 `async_engine.py` 添加详细日志
   - 提交代码

2. **第二步：运行测试，收集日志**（10 分钟）
   - 运行失败的测试
   - 分析日志输出
   - 确定是情况 A、B、C 还是 D

3. **第三步：修复根本原因**（30-60 分钟）
   - 根据诊断结果，实施对应的修复
   - 可能需要修改配置、修复逻辑、改进清理等

4. **第四步：验证和清理**（30 分钟）
   - 运行完整测试套件
   - 多次运行确保稳定
   - 清理调试日志（保留关键的）
   - 更新文档

## 预期结果

- ✅ 找到 `scheduler.schedule()` 返回空的真正原因
- ✅ 修复配置、逻辑或状态管理问题
- ✅ 所有测试通过，包括并发测试
- ✅ 代码更健壮，有详细的日志辅助调试

## 总结

**核心思路：**
- 不掩盖问题，而是通过详细日志找到根本原因
- 根据诊断结果，针对性地修复配置、逻辑或状态问题
- 验证修复，确保稳定性

这个方案的优势：
1. **系统化诊断** - 通过日志精确定位问题
2. **针对性修复** - 根据实际情况选择修复方案
3. **可验证** - 修复后可以验证是否真正解决问题
4. **可维护** - 留下的日志对未来调试也有帮助

---

**你是否同意这个方案？如果同意，我立即开始实施阶段 1（增强日志）。**
