# AsyncEngine 并发测试失败 - 根本原因分析

## 问题现象

- ✅ 独立脚本测试通过（`test_concurrent_debug.py`）
- ✅ TestClient 独立测试通过（`test_testclient_concurrent.py`）
- ❌ pytest 中的并发测试失败（`test_concurrent_requests`）
- 错误：`TimeoutError` - Future 在 60 秒后超时

## 之前的错误结论

之前认为是 **TestClient 的限制**，但这是错误的！

### 为什么不是 TestClient 的问题？

用户的观点是正确的：

```
HTTP 请求 (TestClient) → FastAPI 路由 → InferenceService.generate()
                                         ↓
                          AsyncEngine.submit_request() → Queue
                                         ↓
                          future.result() 阻塞等待

后台线程（独立运行）:
  Queue → scheduler → model → future.set_result()
```

**架构分析：**
1. TestClient 只负责调用 FastAPI 路由（同步调用）
2. 路由调用 `InferenceService.generate()`，提交请求到队列
3. HTTP 线程在 `future.result()` 处阻塞等待
4. **后台线程完全独立运行**，不受 HTTP 层影响
5. 理论上，即使 HTTP 层有问题，后台线程也应该正常工作

所以，TestClient 不可能是根本原因。

## 真正的问题

### 问题定位

从测试日志：
```
INFO Processed 3 new requests from queue
ERROR Generation failed: TimeoutError
```

说明：
1. ✅ 请求成功提交到队列
2. ✅ 后台线程从队列取出请求
3. ✅ 调用 `scheduler.add_request()` 把请求加入 `waiting` 队列
4. ❌ **但是后台线程没有真正执行模型推理**

### 根本原因推测

**问题出在 `_background_loop()` 的逻辑：**

```python
def _background_loop(self):
    while not self._shutdown_event.is_set():
        # 1. 处理新请求
        self._process_new_requests()  # 从 Queue 取出，加入 scheduler.waiting

        # 2. 检查是否有待处理的请求
        if self._has_pending_requests():  # ← 关键检查
            self._step()  # 执行一步生成
        else:
            time.sleep(0.001)
```

**`_has_pending_requests()` 的实现：**
```python
def _has_pending_requests(self) -> bool:
    return self.engine.scheduler.has_unfinished_requests()
    # 等价于: len(waiting) > 0 or len(running) > 0
```

**`_step()` 的实现：**
```python
def _step(self):
    sched_output = self.engine.scheduler.schedule()

    if sched_output.is_empty:  # ← 关键点
        logger.warning("Scheduler returned empty output...")
        return  # 直接返回，不处理

    # 执行模型...
    model_output = self.engine.model_runner.execute_model(...)
    finished = self.engine.scheduler.update_from_output(...)

    for seq in finished:
        self._handle_finished_sequence(seq)  # 设置 future.set_result()
```

### 可能的死锁场景

**场景 1：scheduler.schedule() 持续返回空结果**

如果 `scheduler.schedule()` 因为某种原因（资源不足、配置问题等）持续返回空的 `SchedulerOutput`：

1. 请求在 `waiting` 队列中
2. `_has_pending_requests()` 返回 `True`
3. 调用 `_step()`
4. `scheduler.schedule()` 返回空结果
5. `_step()` 直接 return，**什么都不做**
6. 下一轮循环，重复 2-5
7. **死循环**：请求永远不会被处理，Future 永远不会完成

**场景 2：并发初始化问题**

在 pytest 环境中，可能存在：
- Engine/Scheduler 的初始化状态不正确
- BlockManager 的状态异常
- 某些资源在并发测试间没有正确清理

### 为什么独立脚本能通过？

独立脚本和 pytest 的区别：
1. **初始化时机**：独立脚本是全新的进程，pytest 在同一进程中运行多个测试
2. **资源状态**：pytest 中可能有前面测试的残留状态
3. **日志级别**：pytest 可能没有打印所有 DEBUG 日志
4. **时序差异**：pytest 的 fixture 初始化可能有微妙的时序问题

## 解决方案

### 方案 1：增强日志，找出真正原因（推荐）

**目标：** 搞清楚为什么 `scheduler.schedule()` 返回空结果

**步骤：**
1. 在 `AsyncEngine._step()` 中增加详细日志
2. 在 `Scheduler.schedule()` 中增加详细日志，记录：
   - 为什么没有调度请求
   - 资源状态（blocks、tokens 等）
3. 运行失败的测试，查看日志输出
4. 根据日志定位具体问题

**修改位置：**
- `minillm/async_engine.py:_step()`
- `minillm/scheduler/scheduler.py:schedule()`

### 方案 2：修复潜在的死循环

**问题：** 当 `schedule()` 返回空结果时，`_step()` 直接返回，可能导致死循环

**解决：** 添加保护机制

```python
def _background_loop(self):
    empty_schedule_count = 0  # 计数器

    while not self._shutdown_event.is_set():
        self._process_new_requests()

        if self._has_pending_requests():
            sched_output = self.engine.scheduler.schedule()

            if sched_output.is_empty:
                empty_schedule_count += 1

                # 如果连续多次返回空，记录详细信息
                if empty_schedule_count >= 10:
                    logger.error(
                        f"Scheduler returned empty output {empty_schedule_count} times! "
                        f"waiting={len(self.engine.scheduler.waiting)}, "
                        f"running={len(self.engine.scheduler.running)}, "
                        f"pending_requests={len(self._pending_requests)}"
                    )

                # 短暂休眠，避免空转
                time.sleep(0.001)
            else:
                empty_schedule_count = 0  # 重置计数器
                self._step()
        else:
            empty_schedule_count = 0
            time.sleep(0.001)
```

### 方案 3：检查 Scheduler 的资源约束

**可能的问题：**
- `max_num_seqs` 设置过小
- `max_num_batched_tokens` 设置过小
- BlockManager 的 blocks 不足
- Prefill 阶段需要的 tokens 超过限制

**检查：**
```python
# 在 conftest.py 中
config = SchedulerConfig(
    max_num_seqs=8,  # ← 确保足够大
    max_model_len=2048,
    max_num_batched_tokens=2048,  # ← 确保足够大
    ...
)
```

### 方案 4：修复 fixture 的清理逻辑

**可能的问题：** pytest 的 fixture 在测试间没有正确清理资源

**检查：**
- `tests/conftest.py` 中的 `http_test_client` fixture
- 确保每个测试后正确调用 `shutdown()`
- 确保 Engine/Scheduler 的状态被重置

## 推荐的调试步骤

1. **运行单元测试脚本** - 验证基本功能
   ```bash
   python test_debug_scheduler.py
   ```

2. **增强日志** - 修改 AsyncEngine 和 Scheduler，添加详细日志

3. **运行失败的测试** - 查看详细日志
   ```bash
   pytest tests/test_http_integration.py::TestAPIAdvanced::test_concurrent_requests -v -s
   ```

4. **分析日志** - 找出为什么 `schedule()` 返回空

5. **修复根本问题** - 根据日志结果修复

## 总结

- ❌ **不是 TestClient 的问题** - 架构上 TestClient 不影响后台线程
- ✅ **问题在后台线程的调度逻辑** - `scheduler.schedule()` 可能返回空结果导致死循环
- ✅ **需要增强日志** - 找出为什么调度失败
- ✅ **需要添加保护机制** - 避免死循环，超时失败应该有详细错误信息

## 下一步

1. 确认是否要先运行调试脚本验证单个请求
2. 确认是否要增强日志（方案 1）
3. 确认是否要添加保护机制（方案 2）

等待用户确认后再动手实施。
