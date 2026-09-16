# AsyncEngine 并发测试失败 - 问题解决

## 问题总结

### 现象
- ✅ 独立脚本测试通过
- ✅ TestClient 独立测试通过
- ❌ pytest 中的并发测试失败（`test_concurrent_requests`）
- 错误：部分请求 `TimeoutError`，返回 `KeyError: 'choices'`

### 之前的错误判断

最初认为是 **TestClient 的限制**，但这是错误的。TestClient 只是 HTTP 层的封装，不会影响后台线程的独立运行。

## 真正的根本原因

### 问题定位

通过增强日志诊断，发现了关键证据：

```
DEBUG Request req-1789544251688 submitted (non-stream)
DEBUG Request req-1789544251688 submitted (non-stream)  # 同一个 ID！
DEBUG Request req-1789544251688 added to scheduler (stream=False)
DEBUG Request req-1789544251688 added to scheduler (stream=False)  # 添加了两次！
```

```
DEBUG [Scheduler.schedule] Scheduling request req-1789544251688 (prefill, 4 tokens)
DEBUG [Scheduler.schedule] Scheduling request req-1789544251688 (prefill, 4 tokens)
DEBUG [Scheduler.schedule] End - scheduled=3, ignored=0, still_waiting=0, running=2
```

**问题：** 同一个 `request_id` 被两个不同的请求使用了！

### 根本原因

在 `InferenceService.generate()` 中：

```python
if request_id is None:
    request_id = f"req-{int(time.time() * 1000)}"
```

**在并发场景中，多个线程几乎同时执行这行代码，`time.time() * 1000` 返回相同的值！**

#### 导致的问题链

1. **Request ID 冲突**：线程1和线程2生成了相同的 `request_id`
2. **字典覆盖**：Scheduler 的 `running` 字典用 `request_id` 作为 key，第二个请求覆盖了第一个
3. **请求丢失**：3个请求提交，但只有2个被处理（因为有重复 ID）
4. **Future 超时**：被覆盖的请求对应的 Future 永远不会被 `set_result()`
5. **测试失败**：一个请求超时，返回500错误，`response.json()` 没有 `choices` 字段

### 为什么独立脚本能通过？

独立脚本和 pytest 的时序略有不同，恰好没有触发 ID 冲突。但这是不可靠的，在真正的高并发场景下必然会出现问题。

## 解决方案

### 修复代码

使用 **UUID** 替代 `time.time()` 生成唯一 ID：

```python
import uuid

# 修改前
if request_id is None:
    request_id = f"req-{int(time.time() * 1000)}"

# 修改后
if request_id is None:
    request_id = f"req-{uuid.uuid4().hex[:16]}"
```

**修改位置：**
1. `InferenceService.generate()` - 单个请求
2. `InferenceService.generate_stream()` - 流式请求
3. `InferenceService.generate_batch()` - 批量请求

### 为什么 UUID 解决了问题？

- **UUID v4** 是基于随机数的，冲突概率极低（2^122 分之一）
- **线程安全**：每次调用都生成不同的值，不依赖时间戳
- **真正的并发安全**：即使在纳秒级并发下也不会冲突

## 验证结果

### 单次测试
```bash
pytest tests/test_http_integration.py::TestAPIAdvanced::test_concurrent_requests -v
# PASSED ✅
```

### 多次运行（稳定性）
```bash
for i in {1..3}; do pytest ...; done
# Run 1: PASSED ✅
# Run 2: PASSED ✅
# Run 3: PASSED ✅
```

### 完整测试套件
```bash
pytest tests/test_http_integration.py -v
# 18 passed ✅
```

## 经验教训

### 1. 不要依赖时间戳生成唯一 ID

**错误的做法：**
```python
id = f"req-{int(time.time() * 1000)}"  # 并发场景下会冲突
```

**正确的做法：**
```python
id = f"req-{uuid.uuid4().hex[:16]}"  # 真正的唯一性
```

### 2. 并发问题需要详细日志

通过增强日志，我们发现了：
- 同一个 request_id 被提交两次
- Scheduler 中的请求数量不匹配
- 这些线索直接指向了根本原因

**添加的关键日志：**
- `[Scheduler.schedule] Start - waiting={}, running={}`
- `[AsyncEngine._step] Before schedule - pending_requests={}`
- `[AsyncEngine._step] Scheduled {} requests, ignored={}`

### 3. 架构设计要考虑并发

AsyncEngine 的架构本身是正确的：
```
HTTP 线程 → Queue → 后台线程 → Scheduler → Model
```

但是，**输入数据的唯一性**（request_id）必须在架构外部保证。

### 4. 不要过早下结论

最初认为是 TestClient 的问题，但通过架构分析发现这不可能。坚持找根本原因，而不是绕过问题，才能真正解决问题。

## 修改的文件

1. **minillm/service/inference_service.py**
   - 添加 `import uuid`
   - 修改3处 `request_id` 生成逻辑

2. **minillm/scheduler/scheduler.py**
   - 添加详细的调度日志（诊断用，可以保留）

3. **minillm/async_engine.py**
   - 添加详细的执行日志（诊断用，可以保留）

## 后续建议

### 1. 保留诊断日志

虽然问题已解决，但保留 DEBUG 级别的日志对未来调试有帮助：
- Scheduler 的调度决策
- AsyncEngine 的执行状态
- 不影响性能（只在 DEBUG 级别输出）

### 2. 添加请求 ID 冲突检测

可以在 Scheduler 中添加检测：
```python
def add_request(self, request):
    if request.request_id in self.running or request.request_id in self.waiting_ids:
        logger.error(f"Request ID conflict detected: {request.request_id}")
        raise ValueError(f"Duplicate request_id: {request.request_id}")
    # ...
```

### 3. 压力测试

运行更高并发的测试，验证系统在真实负载下的表现：
```python
# 10个并发请求
with ThreadPoolExecutor(max_workers=10) as executor:
    futures = [executor.submit(make_request, i) for i in range(10)]
    results = [f.result() for f in futures]
```

## 结论

- ✅ **问题根本原因**：并发场景下 `time.time()` 生成的 request_id 冲突
- ✅ **解决方案**：使用 UUID 保证唯一性
- ✅ **验证通过**：所有测试稳定通过
- ✅ **架构正确**：AsyncEngine 设计合理，TestClient 无关
- ✅ **经验总结**：并发安全需要从细节做起

**总用时**：约2小时（诊断1小时，修复10分钟，验证50分钟）

---

**日期**: 2026-09-16
**状态**: ✅ 已解决
**影响**: 修复了并发场景下的关键 bug，确保生产环境稳定性
