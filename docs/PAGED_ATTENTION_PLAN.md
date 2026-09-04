# Paged Attention 实现计划

## 一、背景与目标

### 1.1 当前问题
- **KV Cache 内存管理效率低**：当前实现为每个序列独立存储完整的 KV cache（`past_key_values`），导致：
  - 内存碎片化严重
  - 无法高效共享 prefix（如 system prompt）
  - 难以动态调整批量大小

- **批处理能力受限**：`ModelRunner` 中由于 KV cache 格式问题，无法真正批量处理 decode 阶段

### 1.2 Paged Attention 的优势
根据 vLLM 的设计，Paged Attention 带来以下改进：
1. **内存利用率提升**：将 KV cache 划分为固定大小的 blocks，减少碎片
2. **Prefix 共享**：相同 prefix 的序列可以共享 blocks（Prefix Caching）
3. **动态内存分配**：按需分配/释放 blocks，支持更大的批量
4. **真正的批处理**：decode 阶段可以高效批量计算

### 1.3 实现目标
**阶段 1（本次实现）**：
- ✅ 实现基础的 Block-based KV Cache 管理
- ✅ 集成到现有的 Scheduler 和 ModelRunner
- ✅ 支持 prefill 和 decode 阶段
- ❌ 暂不实现 Prefix Caching（下一阶段）
- ❌ 暂不实现 Flash Attention 集成（下一阶段）

## 二、架构设计

### 2.1 核心概念

```
┌─────────────────────────────────────────────────────────────┐
│                        Sequence                             │
│  ┌───────────────────────────────────────────────────────┐ │
│  │ Prompt: "Hello world, how"  Generated: "are you"     │ │
│  │ Total tokens: 7                                       │ │
│  └───────────────────────────────────────────────────────┘ │
│                            │                                │
│                            ▼                                │
│                    Block Table (逻辑块 ID)                  │
│                    [0, 3, 7, 15]                           │
└─────────────────────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────┐
│                    BlockManager                             │
│  ┌──────────────────────────────────────────────────────┐  │
│  │  Physical Blocks (GPU memory)                        │  │
│  │  Block 0: [k0, k1, ..., k15]  ← 已满                │  │
│  │  Block 3: [k16, k17, ..., k31] ← 已满               │  │
│  │  Block 7: [k32, k33, ..., k47] ← 已满               │  │
│  │  Block 15: [k48, k49, k50, ...]  ← 部分填充         │  │
│  │  ...                                                  │  │
│  │  Free blocks: [1, 2, 4, 5, 6, 8, ...]               │  │
│  └──────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────┐
│                Physical KV Cache Tensor                     │
│         [num_blocks, 2, num_kv_heads, block_size, head_dim]│
│                                                             │
│  Key/Value 数据实际存储在这个连续的 tensor 中                │
└─────────────────────────────────────────────────────────────┘
```

**关键参数**：
- `block_size`：每个 block 存储的 token 数，通常设为 16
- `num_blocks`：GPU 内存中的总 block 数
- Block Table：每个序列维护的逻辑到物理块的映射

### 2.2 模块划分

```
minillm/
├── attention/
│   ├── __init__.py
│   ├── block_manager.py          # Block 分配和管理
│   ├── block_table.py            # Block Table 数据结构
│   └── paged_attention.py        # Paged Attention 计算（初版用 PyTorch 实现）
├── core/
│   ├── model_runner.py           # 需要改造，集成 BlockManager
│   └── model_runner_output.py
├── scheduler/
│   └── scheduler.py              # 需要改造，与 BlockManager 协作
└── generation/
    └── sequence.py               # 需要改造，添加 block_table 字段
```

### 2.3 核心组件接口

#### 2.3.1 BlockManager
```python
class BlockManager:
    """管理 KV cache blocks 的分配、释放和复用"""

    def __init__(
        self,
        block_size: int,              # 每个 block 的 token 数
        num_blocks: int,              # 总 block 数
        num_layers: int,              # 模型层数
        num_kv_heads: int,            # KV heads 数量
        head_dim: int,                # Head 维度
        dtype: torch.dtype,
        device: str,
    ):
        """初始化物理 KV cache 和 free block 队列"""

    def allocate(self, num_blocks: int) -> list[int]:
        """分配指定数量的 blocks，返回 block IDs"""

    def free(self, block_ids: list[int]) -> None:
        """释放 blocks"""

    def can_allocate(self, num_blocks: int) -> bool:
        """检查是否可以分配指定数量的 blocks"""

    def get_num_free_blocks(self) -> int:
        """获取空闲 block 数量"""

    def get_physical_kv_cache(self) -> torch.Tensor:
        """获取物理 KV cache tensor"""
```

#### 2.3.2 BlockTable
```python
@dataclass
class BlockTable:
    """序列的 block table"""

    block_ids: list[int]           # 物理 block IDs
    num_filled_tokens: int         # 已填充的 token 数

    def append_blocks(self, block_ids: list[int]) -> None:
        """添加新的 blocks"""

    def num_blocks(self) -> int:
        """返回 block 数量"""

    def num_tokens(self) -> int:
        """返回可存储的总 token 数"""
```

#### 2.3.3 PagedAttention
```python
def paged_attention(
    query: torch.Tensor,              # [batch, num_heads, seq_len, head_dim]
    key_cache: torch.Tensor,          # [num_blocks, num_kv_heads, block_size, head_dim]
    value_cache: torch.Tensor,        # [num_blocks, num_kv_heads, block_size, head_dim]
    block_tables: torch.Tensor,       # [batch, max_num_blocks_per_seq]
    context_lens: torch.Tensor,       # [batch]
    block_size: int,
    scale: float,
) -> torch.Tensor:
    """
    执行 paged attention 计算

    初版：使用 PyTorch 原生实现
    未来：集成 xFormers 或 Flash Attention
    """
```

## 三、详细实现步骤（TDD 方式）

### Phase 1: Block Manager 基础设施
**目标**：实现 block 的分配、释放和物理存储

#### Step 1.1: BlockTable 数据结构
- [ ] **实现** `BlockTable` 类（`minillm/attention/block_table.py`）
- [ ] **测试** `tests/attention/test_block_table.py`
  - 测试 block 添加
  - 测试 token 计数
  - 测试边界条件

#### Step 1.2: BlockManager 核心
- [ ] **实现** `BlockManager` 类（`minillm/attention/block_manager.py`）
  - 初始化物理 KV cache tensor
  - 实现 free block queue
  - 实现 allocate/free 方法
- [ ] **测试** `tests/attention/test_block_manager.py`
  - 测试初始化
  - 测试分配和释放
  - 测试内存不足情况
  - 测试并发分配

### Phase 2: Paged Attention 计算
**目标**：实现基于 block 的 attention 计算

#### Step 2.1: 基础 Paged Attention（Prefill）
- [ ] **实现** `paged_attention_prefill`（`minillm/attention/paged_attention.py`）
  - 处理 prefill 阶段的 attention
  - 将 KV 写入 block cache
- [ ] **测试** `tests/attention/test_paged_attention_prefill.py`
  - 测试单个序列 prefill
  - 测试多个序列 prefill
  - 对比原生 attention 的数值正确性

#### Step 2.2: Paged Attention（Decode）
- [ ] **实现** `paged_attention_decode`（`minillm/attention/paged_attention.py`）
  - 从 block cache 读取 KV
  - 计算 decode 阶段的 attention
- [ ] **测试** `tests/attention/test_paged_attention_decode.py`
  - 测试单个序列 decode
  - 测试批量 decode
  - 对比原生 attention 的数值正确性

### Phase 3: Sequence 改造
**目标**：将 Sequence 从存储完整 KV cache 改为 block table

#### Step 3.1: Sequence 结构更新
- [ ] **修改** `Sequence` 类（`minillm/generation/sequence.py`）
  - 添加 `block_table: BlockTable` 字段
  - 移除 `past_key_values` 字段（保留作为过渡）
  - 添加 `num_blocks` 属性
- [ ] **测试** `tests/test_sequence.py`（更新现有测试）
  - 测试新字段
  - 测试向后兼容

### Phase 4: Scheduler 集成
**目标**：让 Scheduler 与 BlockManager 协作进行块分配

#### Step 4.1: Scheduler + BlockManager 集成
- [ ] **修改** `Scheduler.__init__`（添加 `block_manager` 参数）
- [ ] **修改** `Scheduler.schedule()`
  - 调度前检查 block 可用性
  - 为新序列分配 blocks
- [ ] **修改** `Scheduler.update_from_output()`
  - 为生成新 token 的序列分配 block（如果需要）
  - 释放完成序列的 blocks
- [ ] **测试** `tests/test_scheduler_with_blocks.py`
  - 测试 block 分配逻辑
  - 测试内存不足时的调度决策
  - 测试 block 释放

### Phase 5: ModelRunner 改造
**目标**：让 ModelRunner 使用 paged attention

#### Step 5.1: Attention 层适配
- [ ] **修改** `Qwen3_5Attention.forward`
  - 添加 `use_paged_attention` 参数
  - 支持传入 `block_table` 和 `block_manager`
  - 在 prefill/decode 阶段调用 paged attention
- [ ] **测试** `tests/models/test_qwen3_5_attention_paged.py`
  - 测试 prefill 阶段
  - 测试 decode 阶段
  - 对比原实现的数值一致性

#### Step 5.2: ModelRunner 集成
- [ ] **修改** `ModelRunner`
  - 添加 `block_manager` 字段
  - 修改 `_prepare_batch_inputs`：传递 block tables
  - 修改 `_forward_batch`：使用 paged attention
  - 修改 `_organize_kv_caches`：不再返回 KV（已在 block 中）
- [ ] **测试** `tests/test_model_runner_paged.py`
  - 测试批量 prefill
  - 测试批量 decode
  - 测试混合批次

### Phase 6: Engine 集成与端到端测试
**目标**：完整打通，确保功能正确

#### Step 6.1: Engine 适配
- [ ] **修改** `Engine.__init__`
  - 初始化 `BlockManager`
  - 传递给 `Scheduler` 和 `ModelRunner`
- [ ] **测试** `tests/test_engine_e2e_paged.py`
  - 端到端生成测试
  - 对比启用/不启用 paged attention 的输出一致性
  - 性能对比测试

#### Step 6.2: 对比测试（与 HF 对比）
- [ ] **测试** `tests/compare_paged_with_hf.py`
  - 使用相同 prompt 生成
  - 对比 token-by-token 的输出
  - 验证数值一致性

## 四、配置与参数

### 4.1 新增配置
在 `SchedulerConfig` 中添加：
```python
@dataclass
class SchedulerConfig:
    # ... 现有字段 ...

    # Paged Attention 配置
    block_size: int = 16                    # 每个 block 的 token 数
    num_gpu_blocks: int | None = None       # GPU block 数（None 则自动计算）
    gpu_memory_utilization: float = 0.9     # GPU 内存利用率
```

### 4.2 自动计算 num_blocks
根据可用 GPU 内存和模型参数自动计算：
```python
def calculate_num_blocks(
    total_gpu_memory: int,
    model_memory: int,
    cache_config: CacheConfig,
    gpu_memory_utilization: float,
) -> int:
    available_memory = total_gpu_memory * gpu_memory_utilization - model_memory
    block_memory = cache_config.get_block_memory_size()
    return available_memory // block_memory
```

## 五、测试策略

### 5.1 单元测试
每个模块都有对应的单元测试，测试覆盖：
- ✅ 正常路径
- ✅ 边界条件
- ✅ 错误处理
- ✅ 数值正确性

### 5.2 集成测试
- 测试 Scheduler + BlockManager 协作
- 测试 ModelRunner + PagedAttention 集成
- 测试 Engine 端到端流程

### 5.3 对比测试
- 与原实现对比（确保输出一致）
- 与 HuggingFace 对比（确保正确性）
- 性能对比（内存和速度）

### 5.4 压力测试
- 大批量并发请求
- 内存不足场景
- 长序列生成

## 六、实现顺序总结

```
Phase 1: Block 基础设施
  ├─ Step 1.1: BlockTable (数据结构)        ← 第 1 步
  └─ Step 1.2: BlockManager (核心逻辑)      ← 第 2 步

Phase 2: Paged Attention 计算
  ├─ Step 2.1: Prefill Attention           ← 第 3 步
  └─ Step 2.2: Decode Attention            ← 第 4 步

Phase 3: Sequence 改造
  └─ Step 3.1: 更新 Sequence 结构          ← 第 5 步

Phase 4: Scheduler 集成
  └─ Step 4.1: Scheduler + BlockManager    ← 第 6 步

Phase 5: ModelRunner 改造
  ├─ Step 5.1: Attention 层适配            ← 第 7 步
  └─ Step 5.2: ModelRunner 集成            ← 第 8 步

Phase 6: Engine 集成
  ├─ Step 6.1: Engine 适配                 ← 第 9 步
  └─ Step 6.2: 端到端测试                  ← 第 10 步
```

## 七、预期收益

### 7.1 内存优化
- **减少碎片**：block-based 管理相比完整 tensor 存储
- **预期提升**：30-50% 内存利用率提升（根据 vLLM 论文）

### 7.2 吞吐量提升
- **批处理能力**：可以处理更多并发请求
- **预期提升**：2-3x 吞吐量（在高并发场景）

### 7.3 功能扩展
- 为下一阶段 Prefix Caching 打下基础
- 为集成 Flash Attention 做准备

## 八、风险与应对

### 8.1 风险
1. **数值精度**：Paged attention 可能引入精度差异
   - **应对**：严格的对比测试，容忍度设为 1e-3

2. **性能回退**：小批量场景下可能比原实现慢
   - **应对**：保留原实现作为 fallback，自动选择

3. **复杂度上升**：代码复杂度增加，维护成本上升
   - **应对**：充分的文档和测试

### 8.2 回退方案
在 `SchedulerConfig` 中添加：
```python
use_paged_attention: bool = True  # 可关闭 paged attention
```

## 九、未来扩展（下一阶段）

1. **Prefix Caching**：复用相同 prefix 的 blocks
2. **Flash Attention**：集成高效的 attention kernel
3. **Sliding Window Attention**：支持长序列模型
4. **跨序列 Batching**：更智能的批处理策略
5. **Block 淘汰策略**：LRU/LFU 等策略优化内存使用

## 十、参考资料

- vLLM Paper: "Efficient Memory Management for Large Language Model Serving with PagedAttention"
- vLLM 代码：`/home/ker/code/vllm/vllm/v1/`
- Flash Attention: https://github.com/Dao-AILab/flash-attention
