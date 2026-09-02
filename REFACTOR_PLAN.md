# Qwen 模块化重构计划

## 目标
1. 将 qwen1 (qwen.py) 的代码模块化
2. 提取通用组件到公共模块
3. 实现 qwen1 和 qwen3.5 的代码复用

## 可复用的通用组件

### 1. MLP 层（SwiGLU）✅ **高优先级**
**位置**: `minillm/layers/mlp.py` (新建)

**原因**:
- qwen1 和 qwen3.5 使用相同的 SwiGLU 架构
- 大多数现代 LLM (Llama, Qwen, Mistral) 都使用这个结构
- 只是权重命名不同（w1/w2/c_proj vs gate_proj/up_proj/down_proj）

**实现**:
```python
class SwiGLU_MLP(nn.Module):
    """标准 SwiGLU MLP，适用于 Qwen1/3.5, Llama 等"""
    def __init__(self, hidden_size, intermediate_size, hidden_act="silu", bias=False)
    def forward(self, x) -> torch.Tensor
```

**受益模型**: Qwen1, Qwen3.5, 未来的 Llama/Mistral

---

### 2. RoPE (旋转位置编码) ✅ **高优先级**
**位置**: `minillm/layers/rotary_embedding.py` (已存在，需扩展)

**当前状态**:
- 已有 `apply_rotary_pos_emb()` 工具函数 ✅
- 已有 `Qwen3_5TextRotaryEmbedding` 类 (支持 partial rotary + MRoPE)
- qwen1 中的 RoPE 是内嵌在 attention 中的 (qwen.py:347-416)

**需要做的**:
1. 添加标准的 `RotaryEmbedding` 基类（不带 MRoPE）
2. qwen1 可以使用标准版本
3. qwen3.5 继续使用 `Qwen3_5TextRotaryEmbedding`（支持 MRoPE）

**实现**:
```python
class RotaryEmbedding(nn.Module):
    """标准 RoPE，适用于 Qwen1, Llama 等"""
    def __init__(self, dim, max_position_embeddings, base=10000.0)
    def forward(self, x, position_ids) -> tuple[torch.Tensor, torch.Tensor]

class Qwen3_5TextRotaryEmbedding(RotaryEmbedding):
    """扩展版本，支持 partial rotary + MRoPE"""
```

**受益模型**: Qwen1, Qwen3.5, Llama

---

### 3. RMSNorm ✅ **中优先级**
**位置**: `minillm/layers/rms_norm.py` (已存在，需扩展)

**当前状态**:
- 已有 `Qwen3_5RMSNorm` (weight 初始化为 0，使用 1+weight)
- qwen1 使用 PyTorch 内置的 `nn.RMSNorm` (标准版本)

**需要做的**:
添加标准 RMSNorm 类（weight 初始化为 1）

**实现**:
```python
class RMSNorm(nn.Module):
    """标准 RMSNorm (weight=1)，适用于 Qwen1, Llama 等"""

class Qwen3_5RMSNorm(nn.Module):
    """Qwen3.5 特殊版本 (weight=0, 使用 1+weight)"""
```

**受益模型**: Qwen1, Llama (标准版), Qwen3.5 (特殊版)

---

### 4. GQA 辅助函数 ✅ **中优先级**
**位置**: `minillm/layers/attention_utils.py` (新建)

**当前状态**:
- qwen3.5 中有 `repeat_kv()` 函数 (attention.py:9-24)
- qwen1 是 MHA 不需要，但未来很多模型都会用 GQA

**实现**:
```python
def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """GQA 的 KV 重复，将 num_kv_heads 扩展到 num_heads"""
```

**受益模型**: Qwen3.5, 未来的 GQA 模型 (Llama3, Mistral)

---

### 5. Causal Mask 生成 ✅ **低优先级**
**位置**: `minillm/layers/attention_utils.py` (新建)

**当前状态**:
- qwen1 中有 `_make_causal_mask()` (qwen.py:183-221)
- 这是标准操作，所有自回归模型都需要

**实现**:
```python
def make_causal_mask(
    query_length: int,
    key_length: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """生成因果注意力 mask [1, 1, query_length, key_length]"""
```

**受益模型**: Qwen1, Qwen3.5, Llama, 所有自回归模型

---

## Qwen1 模块化重构

### 当前结构 (qwen.py)
```
QWenLMHeadModel (430 行)
├── wte (embedding)
├── h (layers) - 通过 _build_layer 动态构建
├── ln_f (final norm)
├── lm_head
└── 内嵌的前向传播逻辑:
    ├── _layer_forward
    ├── _attention_forward  (85 行)
    ├── _apply_rotary_pos_emb (67 行)
    ├── _rotate_half
    ├── _mlp_forward (12 行)
    └── _make_causal_mask (39 行)
```

### 目标结构 (参考 qwen3.5)
```
minillm/models/qwen1/
├── __init__.py
├── model.py (QWenLMHeadModel - 主模型)
├── decoder.py (QwenDecoderLayer - 单层)
├── attention.py (QwenAttention - 注意力机制)
└── loader.py (权重加载逻辑)
```

### 模块划分

#### 1. `minillm/models/qwen1/attention.py`
```python
class QwenAttention(nn.Module):
    """Qwen1 的多头注意力 (MHA)"""
    - q_proj, k_proj, v_proj (c_attn 拆分)
    - o_proj (c_proj)
    - RoPE 应用
    - 使用公共的 RotaryEmbedding
```

#### 2. `minillm/models/qwen1/decoder.py`
```python
class QwenDecoderLayer(nn.Module):
    """Qwen1 的 Decoder Layer"""
    - self_attn: QwenAttention
    - mlp: SwiGLU_MLP (复用公共组件!)
    - input_layernorm: RMSNorm
    - post_attention_layernorm: RMSNorm
```

#### 3. `minillm/models/qwen1/model.py`
```python
class QWenLMHeadModel(BaseModel):
    """Qwen1 主模型"""
    - wte: nn.Embedding
    - layers: nn.ModuleList[QwenDecoderLayer]
    - norm: RMSNorm
    - lm_head: nn.Linear
    - forward() 简化，调用各层的 forward
```

#### 4. `minillm/models/qwen1/loader.py`
```python
- 权重加载逻辑 (从 load_weights 中提取)
- 权重名称映射
```

---

## 实施步骤

### Phase 1: 创建公共组件 ✅
1. ✅ `minillm/layers/mlp.py` - SwiGLU_MLP
2. ✅ `minillm/layers/rotary_embedding.py` - 添加标准 RotaryEmbedding
3. ✅ `minillm/layers/rms_norm.py` - 添加标准 RMSNorm
4. ✅ `minillm/layers/attention_utils.py` - repeat_kv, make_causal_mask

### Phase 2: Qwen1 模块化 ✅
1. 创建 `minillm/models/qwen1/` 目录
2. 实现 `attention.py` (提取 _attention_forward)
3. 实现 `decoder.py` (提取 _layer_forward, 使用公共 MLP)
4. 实现 `model.py` (简化主模型)
5. 实现 `loader.py` (权重加载)

### Phase 3: 更新 Qwen3.5 使用公共组件 ✅
1. `qwen3_5/mlp.py` - 考虑继承 SwiGLU_MLP 或直接使用
2. 更新导入路径

### Phase 4: 测试 ✅
1. 运行现有 qwen1 测试
2. 确保权重加载正确
3. 确保输出一致性

---

## 复用对比表

| 组件 | Qwen1 | Qwen3.5 | 公共模块 | 备注 |
|------|-------|---------|----------|------|
| **MLP** | SwiGLU | SwiGLU | ✅ `layers/mlp.py` | 完全相同的架构 |
| **RoPE** | 标准 RoPE | Partial + MRoPE | ✅ `layers/rotary_embedding.py` | 基类+子类 |
| **RMSNorm** | 标准 (w=1) | 特殊 (w=0) | ✅ `layers/rms_norm.py` | 两个版本 |
| **Causal Mask** | 标准 | 标准 | ✅ `layers/attention_utils.py` | 完全相同 |
| **Attention** | MHA | GQA + Gate | ❌ 保持独立 | 差异太大 |
| **Weight Loading** | 专用映射 | 专用映射 | ❌ 保持独立 | 命名规则不同 |

---

## 预期收益

1. **代码复用**: MLP、RoPE、RMSNorm 等组件只需维护一份
2. **易于扩展**: 添加新模型时可直接使用公共组件
3. **代码清晰**: qwen1 从 430 行单文件拆分为多个 100-200 行的模块
4. **测试友好**: 每个组件可以独立测试
5. **未来兼容**: 为 Llama、Mistral 等模型奠定基础

---

## 注意事项

1. **保持向后兼容**: 确保 `from minillm.models import QWenLMHeadModel` 仍然工作
2. **权重加载**: 仔细处理权重名称映射，确保加载正确
3. **测试覆盖**: 每一步重构都要运行测试确保正确性
4. **渐进式重构**: 先公共组件，再模块化，最后优化
