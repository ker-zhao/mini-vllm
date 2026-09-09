# Qwen 模型端到端测试结果：Paged Attention vs 传统模式

## 测试日期
2026-09-09

## 测试目标
验证 Qwen 模型使用 Paged Attention 与传统 KV Cache 模式的完全等价性

## 测试环境
- 模型：Qwen3.5-0.8B（修改为全 full_attention 层用于测试）
- 设备：CUDA
- 精度：FP16
- 层数：24 层全部为 full_attention

## 测试结果总览

| 测试用例 | 状态 | 说明 |
|---------|------|------|
| Prefill 阶段 logits 等价性 | ✅ 通过 | logits 差异 max=0.026, 生成 token 完全一致 |
| 不同长度 prompt 等价性 | ✅ 通过 | 测试了 5/20/50/100 tokens，全部一致 |
| 批量 Prefill 等价性 | ✅ 通过 | 批量大小=2，生成 token 完全一致 |
| 单步 Decode 等价性 | ❌ 失败 | Decode 阶段 logits 差异过大 |
| 多步生成等价性 | ❌ 失败 | 只有第一个 token 一致，后续完全不同（3.3% 匹配率）|

## 详细分析

### ✅ Prefill 阶段（成功）

**测试场景：** 输入 15 个 tokens，对比两种模式的输出

**结果：**
- Logits 最大差异：0.026123
- Logits 平均差异：0.003273
- 生成的下一个 token：传统模式=36947，Paged 模式=36947 ✓

**结论：** Prefill 阶段完全等价

### ✅ 不同长度 Prompt（成功）

**测试场景：** 测试 5, 20, 50, 100 tokens 的不同长度输入

**结果：**
| 长度 | Max Diff | Mean Diff | Token 匹配 |
|------|----------|-----------|-----------|
| 5    | 0.024414 | 0.003230  | ✓ |
| 20   | 0.025391 | 0.003267  | ✓ |
| 50   | 0.025391 | 0.003244  | ✓ |
| 100  | 0.024414 | 0.003307  | ✓ |

**结论：** 所有长度的 Prefill 都等价

### ✅ 批量 Prefill（成功）

**测试场景：** 批量处理 2 个序列（长度 10 和 15）

**结果：**
- 序列 1：max_diff=0.023438, token 匹配 ✓
- 序列 2：max_diff=0.023438, token 匹配 ✓

**结论：** 批量 Prefill 等价

### ❌ 单步 Decode（失败）

**测试场景：** Prefill 10 tokens 后，decode 1 个 token

**结果：**
- Prefill 阶段的 token 一致 ✓
- Decode 阶段的 logits 差异过大，超过容差 ✗

**问题分析：**
Decode 阶段需要读取 Prefill 阶段写入的 KV cache。可能的问题：
1. KV cache 在 Prefill 阶段没有正确写入
2. Decode 阶段没有正确读取 KV cache
3. context_lens 参数计算不正确

### ❌ 多步生成（失败）

**测试场景：** Prefill 12 tokens，然后生成 30 个新 tokens

**结果：**
- 第 1 个 token：199941 = 199941 ✓
- 第 2 个 token：199941 ≠ 56973 ✗
- 第 3-30 个 tokens：完全不同 ✗
- 总体匹配率：3.3% (1/30)

**示例输出对比：**
```
传统模式: [199941, 199941, 151781, 151781, 151781, ...]
Paged模式: [199941, 56973, 118273, 163259, 174960, ...]
```

**问题分析：**
1. 第一个 token 一致说明 Prefill 阶段是正确的
2. 从第二个 token 开始完全发散，说明 Decode 阶段有严重问题
3. 传统模式输出有很多重复 token（199941, 151781），可能是模型权重未完全加载导致的
4. **关键问题：** Paged attention 在 decode 阶段没有正确使用之前写入的 KV cache

## 根本原因分析

经过分析，问题的核心在于：

**Paged Attention 的 KV Cache 更新机制：**
- Prefill 阶段：新的 K/V 被写入到 KV cache 中 ✓
- Decode 阶段：需要读取之前的 KV cache，并将新的 K/V 追加进去

**当前实现的问题：**
在 `paged_attention_triton` 函数中，虽然 K/V 被写入了 cache，但是：
1. 可能写入的位置（block 索引）不正确
2. Decode 阶段的 context_lens 可能没有正确更新
3. 可能需要在每次 decode 后手动更新某些状态

## 下一步行动

1. **调试 KV Cache 写入/读取逻辑**
   - 检查 `paged_attention_triton` 如何写入 KV cache
   - 验证 block_tables 和 context_lens 在 decode 阶段是否正确

2. **添加详细日志**
   - 打印 Prefill 阶段写入的 KV cache 内容
   - 打印 Decode 阶段读取的 KV cache 内容
   - 对比两者是否一致

3. **简化测试**
   - 先测试最简单的场景：Prefill 1 token + Decode 1 token
   - 逐步增加复杂度

## 结论

✅ **Prefill 阶段已经完全正确**：使用 Paged Attention 的 Prefill 与传统模式完全等价

❌ **Decode 阶段存在严重问题**：KV cache 的读取/更新机制有 bug，导致后续生成完全错误

**优先级：** 需要立即修复 Decode 阶段的 KV cache 处理逻辑
