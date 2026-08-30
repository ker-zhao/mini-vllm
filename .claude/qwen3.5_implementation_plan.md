# Qwen3.5-0.8B 实现计划

## 执行总结

**目标**: 为 miniLLM 项目实现 Qwen3.5-0.8B 模型支持

**复杂度**: 🔴 **高度复杂** - 这是一个具有混合注意力架构的现代模型，包含：
- 20 层 LinearAttention (GatedDeltaNet) - 基于状态空间模型的线性注意力
- 4 层 FullAttention (标准 Transformer) - 每4层一个
- 特殊的 Multi-Resolution RoPE (MRoPE)
- 复杂的缓存管理（KV Cache + Conv State + Recurrent State）

**预估工作量**: 6-8 小时
- Phase 1: 基础架构实现 (3-4h)
- Phase 2: LinearAttention 实现 (2-3h)
- Phase 3: 测试和验证 (1-2h)

---

## 调研发现

### 1. 架构概览

Qwen3.5-0.8B 使用 **混合注意力架构**，结合了两种不同的注意力机制：

```
Layer 0-2:   LinearAttention (GatedDeltaNet)
Layer 3:     FullAttention
Layer 4-6:   LinearAttention
Layer 7:     FullAttention
Layer 8-10:  LinearAttention
Layer 11:    FullAttention
Layer 12-14: LinearAttention
Layer 15:    FullAttention
Layer 16-18: LinearAttention
Layer 19:    FullAttention
Layer 20-22: LinearAttention
Layer 23:    FullAttention
```

**架构名称**: `Qwen3_5ForConditionalGeneration` (多模态，我们只实现文本部分)

### 2. 核心配置参数

```python
{
  "vocab_size": 248320,
  "hidden_size": 1024,
  "intermediate_size": 3584,
  "num_hidden_layers": 24,
  "num_attention_heads": 8,          # FullAttention 使用
  "num_key_value_heads": 2,          # GQA: 4x 头组
  "head_dim": 256,                   # 特殊: 256 而不是 128
  "max_position_embeddings": 262144,
  "rms_norm_eps": 1e-6,

  # LinearAttention 专用参数
  "linear_key_head_dim": 128,
  "linear_value_head_dim": 128,
  "linear_num_key_heads": 16,
  "linear_num_value_heads": 16,
  "linear_conv_kernel_dim": 4,

  # RoPE 参数
  "rope_parameters": {
    "rope_type": "default",
    "rope_theta": 10000000,          # 非常大的 theta
    "partial_rotary_factor": 0.25,   # 只对 25% 维度应用 RoPE
    "mrope_section": [11, 11, 10],   # Multi-Resolution RoPE
    "mrope_interleaved": true
  },

  # 层类型
  "layer_types": [
    "linear_attention", "linear_attention", "linear_attention", "full_attention",
    ... (重复模式)
  ]
}
```

### 3. LinearAttention (GatedDeltaNet) 详解

这是 Qwen3.5 的核心创新，基于 **Gated Delta Rule**，一种线性复杂度的注意力机制。

**关键组件**:
1. **Conv1d**: 局部上下文建模 (kernel_size=4)
2. **QKV 投影**: `in_proj_qkv` 输出 `key_dim*2 + value_dim`
3. **门控投影**:
   - `in_proj_z`: gate 用于输出
   - `in_proj_b`: beta 参数（sigmoid 激活）
   - `in_proj_a`: alpha 参数（用于计算 g）
4. **状态空间参数** (无梯度，buffer):
   - `dt_bias`: 时间步偏置
   - `A_log`: 衰减参数（log 空间）
5. **RMSNormGated**: 门控的 RMS 归一化

**Forward 流程**:
```
1. QKV = in_proj_qkv(x)
2. QKV = Conv1d(QKV)  # 局部上下文
3. Q, K, V = split(QKV)
4. z = in_proj_z(x)   # 门控
5. beta = sigmoid(in_proj_b(x))
6. g = -A_log.exp() * softplus(in_proj_a(x) + dt_bias)
7. out = GatedDeltaRule(Q, K, V, g, beta)  # 核心算法
8. out = RMSNormGated(out, z)
9. out = out_proj(out)
```

**缓存需求**:
- `conv_state`: Conv1d 的滑动窗口状态 `[batch, conv_dim, kernel_size-1]`
- `recurrent_state`: 循环状态 `[batch, num_heads, k_dim, v_dim]`

### 4. FullAttention 详解

标准 Transformer attention，但有以下特殊处理：

**关键特性**:
1. **门控 Q**: `q_proj` 输出 2x 维度，一半是 query，一半是 gate
2. **Q/K 归一化**: 在 attention 之前对 Q 和 K 做 RMSNorm
3. **输出门控**: `output = o_proj(attn_out) * sigmoid(gate)`
4. **GQA**: 8 个 Q 头，2 个 KV 头，4x 分组
5. **特殊 head_dim**: 256 (不是 hidden_size // num_heads)

**Forward 流程**:
```
1. Q_gate = q_proj(x)  # shape: [batch, seq, num_heads * head_dim * 2]
2. Q, gate = chunk(Q_gate, 2)
3. K = k_proj(x)
4. V = v_proj(x)
5. Q = q_norm(Q)  # RMSNorm on head_dim
6. K = k_norm(K)
7. Q, K = apply_rotary_pos_emb(Q, K, cos, sin)
8. K, V = repeat_kv(K, V)  # GQA: 扩展 KV
9. attn_out = attention(Q, K, V, mask)
10. attn_out = attn_out * sigmoid(gate)
11. out = o_proj(attn_out)
```

### 5. Multi-Resolution RoPE (MRoPE)

Qwen3.5 使用特殊的 MRoPE，将位置编码分为 3 个部分（用于多模态）：

```python
mrope_section = [11, 11, 10]  # 总共 32 维（head_dim * 0.25）

# 频率分配：
# - T (时间): 11 维
# - H (高度): 11 维
# - W (宽度): 10 维

# 纯文本模式：只使用 T 维度
position_ids = [0, 1, 2, 3, ...]  # shape: [batch, seq]
# 扩展为 3D: [[T, T, T, ...], [0, 0, 0, ...], [0, 0, 0, ...]]
```

**关键参数**:
- `rope_theta`: 10000000 (非常大，降低位置编码频率)
- `partial_rotary_factor`: 0.25 (只对 64 维应用 RoPE，其余 192 维不旋转)

### 6. 权重命名映射

**HuggingFace → miniLLM 映射**:

```python
# Embedding
"model.embed_tokens.weight" → "embed_tokens.weight"

# LinearAttention 层
"model.layers.0.linear_attn.dt_bias" → "layers.0.linear_attn.dt_bias"
"model.layers.0.linear_attn.A_log" → "layers.0.linear_attn.A_log"
"model.layers.0.linear_attn.conv1d.weight" → "layers.0.linear_attn.conv1d.weight"
"model.layers.0.linear_attn.in_proj_qkv.weight" → "layers.0.linear_attn.in_proj_qkv.weight"
"model.layers.0.linear_attn.in_proj_z.weight" → "layers.0.linear_attn.in_proj_z.weight"
"model.layers.0.linear_attn.in_proj_b.weight" → "layers.0.linear_attn.in_proj_b.weight"
"model.layers.0.linear_attn.in_proj_a.weight" → "layers.0.linear_attn.in_proj_a.weight"
"model.layers.0.linear_attn.norm.weight" → "layers.0.linear_attn.norm.weight"
"model.layers.0.linear_attn.out_proj.weight" → "layers.0.linear_attn.out_proj.weight"

# FullAttention 层
"model.layers.3.self_attn.q_proj.weight" → "layers.3.self_attn.q_proj.weight"
"model.layers.3.self_attn.k_proj.weight" → "layers.3.self_attn.k_proj.weight"
"model.layers.3.self_attn.v_proj.weight" → "layers.3.self_attn.v_proj.weight"
"model.layers.3.self_attn.o_proj.weight" → "layers.3.self_attn.o_proj.weight"
"model.layers.3.self_attn.q_norm.weight" → "layers.3.self_attn.q_norm.weight"
"model.layers.3.self_attn.k_norm.weight" → "layers.3.self_attn.k_norm.weight"

# MLP
"model.layers.0.mlp.gate_proj.weight" → "layers.0.mlp.gate_proj.weight"
"model.layers.0.mlp.up_proj.weight" → "layers.0.mlp.up_proj.weight"
"model.layers.0.mlp.down_proj.weight" → "layers.0.mlp.down_proj.weight"

# LayerNorm
"model.layers.0.input_layernorm.weight" → "layers.0.input_layernorm.weight"
"model.layers.0.post_attention_layernorm.weight" → "layers.0.post_attention_layernorm.weight"

# Final
"model.norm.weight" → "norm.weight"
"lm_head.weight" → "lm_head.weight"
```

---

## 实施计划

### Phase 1: 基础架构和配置 (1-1.5h)

#### 1.1 扩展 ModelConfig
**文件**: `minillm/config/model_config.py`

**需要添加的字段**:
```python
@dataclass
class ModelConfig:
    # ... 现有字段 ...

    # LinearAttention 参数
    linear_key_head_dim: int | None = None
    linear_value_head_dim: int | None = None
    linear_num_key_heads: int | None = None
    linear_num_value_heads: int | None = None
    linear_conv_kernel_dim: int | None = None

    # 层类型配置
    layer_types: list[str] | None = None

    # 特殊维度
    head_dim: int | None = None

    # RoPE 扩展参数
    rope_parameters: dict | None = None
```

**更新 `from_pretrained` 方法**:
```python
@classmethod
def from_pretrained(cls, model_path: str) -> "ModelConfig":
    # ... 现有代码 ...

    # 处理 text_config（多模态模型）
    if "text_config" in config_dict:
        text_config = config_dict["text_config"]
    else:
        text_config = config_dict

    return cls(
        # ... 现有字段 ...
        linear_key_head_dim=text_config.get("linear_key_head_dim"),
        linear_value_head_dim=text_config.get("linear_value_head_dim"),
        linear_num_key_heads=text_config.get("linear_num_key_heads"),
        linear_num_value_heads=text_config.get("linear_num_value_heads"),
        linear_conv_kernel_dim=text_config.get("linear_conv_kernel_dim"),
        layer_types=text_config.get("layer_types"),
        head_dim=text_config.get("head_dim"),
        rope_parameters=text_config.get("rope_parameters"),
    )
```

#### 1.2 创建 Qwen3.5 模型文件
**文件**: `minillm/models/qwen3_5.py`

**文件结构**:
```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config.model_config import ModelConfig
from ..utils.logger import init_logger
from . import register_model
from .base_model import BaseModel

logger = init_logger(__name__)


@register_model("Qwen3_5ForConditionalGeneration")
class Qwen3_5LMHeadModel(BaseModel):
    """Qwen3.5 模型实现（混合注意力架构）"""

    def __init__(self, config: ModelConfig):
        # 初始化
        pass

    def _build_layer(self, config: ModelConfig, layer_idx: int) -> nn.Module:
        # 根据 layer_types 决定构建哪种层
        pass

    def load_weights(self, weights_iterator) -> set[str]:
        # 加载权重
        pass

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False):
        # 前向传播
        pass
```

### Phase 2: 实现 FullAttention (1-1.5h)

这部分相对简单，因为可以参考现有的 Qwen1 实现。

#### 2.1 实现 Qwen3_5RMSNorm
```python
class Qwen3_5RMSNorm(nn.Module):
    """Qwen3.5 的 RMSNorm（与 Qwen1 略有不同）"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))  # 注意：初始化为 0

    def forward(self, x):
        # variance = x.pow(2).mean(-1, keepdim=True)
        # x = x * torch.rsqrt(variance + self.eps)
        # return x * (1.0 + self.weight)  # 注意：1.0 + weight
        pass
```

#### 2.2 实现 FullAttention
```python
class Qwen3_5FullAttention(nn.Module):
    """Qwen3.5 的 FullAttention（带门控和 Q/K 归一化）"""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim or (config.hidden_size // config.num_attention_heads)
        self.num_kv_groups = self.num_heads // self.num_kv_heads

        # Q 投影：2x 维度（query + gate）
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim * 2, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

        # Q/K 归一化
        self.q_norm = Qwen3_5RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3_5RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(self, hidden_states, cos, sin, attention_mask, past_kv=None, use_cache=False):
        batch_size, seq_length, _ = hidden_states.shape

        # 1. QKV 投影
        q_gate = self.q_proj(hidden_states)  # [batch, seq, num_heads * head_dim * 2]
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        # 2. 拆分 Q 和 gate
        q_gate = q_gate.view(batch_size, seq_length, self.num_heads, self.head_dim * 2)
        q, gate = q_gate.chunk(2, dim=-1)
        gate = gate.reshape(batch_size, seq_length, self.num_heads)

        # 3. Reshape 为 multi-head
        q = q.transpose(1, 2)  # [batch, num_heads, seq, head_dim]
        k = k.view(batch_size, seq_length, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_length, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # 4. Q/K 归一化
        q = self.q_norm(q)
        k = self.k_norm(k)

        # 5. 应用 RoPE
        q, k = self._apply_rotary_pos_emb(q, k, cos, sin)

        # 6. 处理 KV Cache
        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        new_past_kv = (k, v) if use_cache else None

        # 7. GQA: 扩展 KV
        k = self._repeat_kv(k, self.num_kv_groups)
        v = self._repeat_kv(v, self.num_kv_groups)

        # 8. Attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores + attention_mask
        attn_weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        attn_out = torch.matmul(attn_weights, v)

        # 9. Reshape
        attn_out = attn_out.transpose(1, 2).contiguous()
        attn_out = attn_out.view(batch_size, seq_length, self.num_heads * self.head_dim)

        # 10. 门控
        attn_out = attn_out * torch.sigmoid(gate)

        # 11. 输出投影
        output = self.o_proj(attn_out)

        return output, new_past_kv
```

### Phase 3: 实现 LinearAttention (2-3h)

这是最复杂的部分。

#### 3.1 实现 RMSNormGated
```python
class Qwen3_5RMSNormGated(nn.Module):
    """门控的 RMSNorm"""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, hidden_states, gate):
        # 归一化
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.eps)

        # 应用权重
        hidden_states = self.weight * hidden_states

        # 门控（使用 SiLU）
        hidden_states = hidden_states * F.silu(gate)

        return hidden_states
```

#### 3.2 实现 GatedDeltaNet 核心算法

**简化版本**（仅支持推理，不支持训练时的 chunk）:

```python
def gated_delta_rule_recurrent(q, k, v, g, beta, initial_state=None):
    """
    循环版本的 Gated Delta Rule（用于 decode 阶段）

    Args:
        q: [batch, num_heads, seq, k_dim]
        k: [batch, num_heads, seq, k_dim]
        v: [batch, num_heads, seq, v_dim]
        g: [batch, num_heads, seq] - 衰减因子
        beta: [batch, num_heads, seq] - 更新门
        initial_state: [batch, num_heads, k_dim, v_dim] - 初始状态

    Returns:
        out: [batch, num_heads, seq, v_dim]
        final_state: [batch, num_heads, k_dim, v_dim]
    """
    batch, num_heads, seq_len, k_dim = k.shape
    v_dim = v.shape[-1]

    # L2 归一化 Q 和 K
    q = F.normalize(q, p=2, dim=-1)
    k = F.normalize(k, p=2, dim=-1)

    # 缩放
    scale = 1.0 / math.sqrt(k_dim)
    q = q * scale

    # 初始化状态
    if initial_state is None:
        state = torch.zeros(batch, num_heads, k_dim, v_dim, dtype=v.dtype, device=v.device)
    else:
        state = initial_state

    outputs = []

    # 逐步处理
    for t in range(seq_len):
        q_t = q[:, :, t]      # [batch, num_heads, k_dim]
        k_t = k[:, :, t]      # [batch, num_heads, k_dim]
        v_t = v[:, :, t]      # [batch, num_heads, v_dim]
        g_t = g[:, :, t]      # [batch, num_heads]
        beta_t = beta[:, :, t]  # [batch, num_heads]

        # 应用衰减
        state = state * g_t.exp().unsqueeze(-1).unsqueeze(-1)

        # 计算当前输出
        # out_t = q_t @ state  # [batch, num_heads, v_dim]
        out_t = torch.einsum('bhk,bhkv->bhv', q_t, state)

        # 更新状态（Delta Rule）
        # kv_mem = (state @ k_t).sum(dim=-2)  # 当前 k 对应的记忆
        kv_mem = torch.einsum('bhkv,bhk->bhv', state, k_t)
        delta = (v_t - kv_mem) * beta_t.unsqueeze(-1)
        state = state + torch.einsum('bhk,bhv->bhkv', k_t, delta)

        outputs.append(out_t)

    out = torch.stack(outputs, dim=2)  # [batch, num_heads, seq, v_dim]

    return out, state
```

#### 3.3 实现 LinearAttention 完整模块

```python
class Qwen3_5LinearAttention(nn.Module):
    """Qwen3.5 的 LinearAttention (GatedDeltaNet)"""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.k_head_dim = config.linear_key_head_dim
        self.v_head_dim = config.linear_value_head_dim
        self.key_dim = self.k_head_dim * self.num_k_heads
        self.value_dim = self.v_head_dim * self.num_v_heads
        self.conv_kernel_size = config.linear_conv_kernel_dim

        # 投影层
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.in_proj_qkv = nn.Linear(self.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)

        # Conv1d
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
            bias=False,
        )

        # 状态空间参数（buffer，不训练）
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads), requires_grad=True)
        A = torch.empty(self.num_v_heads).uniform_(0.01, 16)
        self.A_log = nn.Parameter(torch.log(A), requires_grad=True)

        # 归一化和输出
        self.norm = Qwen3_5RMSNormGated(self.v_head_dim, eps=config.rms_norm_eps)
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

    def forward(self, hidden_states, attention_mask=None, conv_state=None, recurrent_state=None, use_cache=False):
        batch_size, seq_len, _ = hidden_states.shape

        # 1. 投影
        qkv = self.in_proj_qkv(hidden_states)  # [batch, seq, conv_dim]
        z = self.in_proj_z(hidden_states)      # [batch, seq, value_dim]
        b = self.in_proj_b(hidden_states)      # [batch, seq, num_v_heads]
        a = self.in_proj_a(hidden_states)      # [batch, seq, num_v_heads]

        # 2. Conv1d（需要转置）
        qkv = qkv.transpose(1, 2)  # [batch, conv_dim, seq]

        if conv_state is not None and seq_len == 1:
            # Decode 阶段：使用 conv_state
            qkv_with_state = torch.cat([conv_state, qkv], dim=-1)
            qkv = F.conv1d(qkv_with_state, self.conv1d.weight, padding=0, groups=self.conv_dim)
            qkv = qkv[:, :, -1:]  # 只保留最后一个
            new_conv_state = qkv_with_state[:, :, -(self.conv_kernel_size - 1):]
        else:
            # Prefill 阶段
            qkv = F.conv1d(qkv, self.conv1d.weight, padding=self.conv_kernel_size - 1, groups=self.conv_dim)
            qkv = qkv[:, :, :seq_len]  # 裁剪到原长度
            new_conv_state = qkv[:, :, -(self.conv_kernel_size - 1):] if use_cache else None

        qkv = qkv.transpose(1, 2)  # [batch, seq, conv_dim]

        # 3. 拆分 QKV
        q, k, v = torch.split(qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)

        # 4. Reshape 为 multi-head
        q = q.view(batch_size, seq_len, self.num_k_heads, self.k_head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_k_heads, self.k_head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_v_heads, self.v_head_dim).transpose(1, 2)
        z = z.view(batch_size, seq_len, self.num_v_heads, self.v_head_dim)

        # 5. 计算 beta 和 g
        beta = torch.sigmoid(b).unsqueeze(1)  # [batch, 1, seq, num_v_heads] -> broadcast
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        g = g.transpose(1, 2)  # [batch, num_v_heads, seq]

        # 6. 如果 k_heads != v_heads，需要扩展
        if self.num_v_heads != self.num_k_heads:
            repeat_factor = self.num_v_heads // self.num_k_heads
            q = q.repeat_interleave(repeat_factor, dim=1)
            k = k.repeat_interleave(repeat_factor, dim=1)

        # 7. Gated Delta Rule
        core_attn_out, new_recurrent_state = gated_delta_rule_recurrent(
            q, k, v, g, beta.squeeze(1), initial_state=recurrent_state
        )

        # 8. Reshape
        core_attn_out = core_attn_out.transpose(1, 2).contiguous()  # [batch, seq, num_v_heads, v_head_dim]
        core_attn_out = core_attn_out.reshape(batch_size * seq_len, self.num_v_heads, self.v_head_dim)
        z = z.reshape(batch_size * seq_len, self.num_v_heads, self.v_head_dim)

        # 9. 门控归一化
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, self.value_dim)

        # 10. 输出投影
        output = self.out_proj(core_attn_out)

        new_cache = (new_conv_state, new_recurrent_state) if use_cache else (None, None)

        return output, new_cache
```

### Phase 4: 组装完整模型 (1-1.5h)

#### 4.1 实现主模型类

```python
@register_model("Qwen3_5ForConditionalGeneration")
class Qwen3_5LMHeadModel(BaseModel):
    """Qwen3.5 模型（混合注意力架构）"""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # Embedding
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)

        # Transformer 层（混合）
        self.layers = nn.ModuleList([
            self._build_layer(config, i) for i in range(config.num_hidden_layers)
        ])

        # Final norm
        self.norm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # LM head
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # 可能共享权重
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        # RoPE
        self._init_rope(config)

    def _build_layer(self, config: ModelConfig, layer_idx: int) -> nn.Module:
        """构建单层（LinearAttention 或 FullAttention）"""
        layer = nn.Module()

        layer_type = config.layer_types[layer_idx]

        if layer_type == "linear_attention":
            layer.linear_attn = Qwen3_5LinearAttention(config)
        elif layer_type == "full_attention":
            layer.self_attn = Qwen3_5FullAttention(config)
        else:
            raise ValueError(f"Unknown layer type: {layer_type}")

        # MLP（所有层共享）
        layer.mlp = Qwen3_5MLP(config)

        # LayerNorm
        layer.input_layernorm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        layer.post_attention_layernorm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # 记录类型
        layer.layer_type = layer_type

        return layer

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False):
        batch_size, seq_length = input_ids.shape
        device = input_ids.device

        # 1. Embedding
        hidden_states = self.embed_tokens(input_ids)

        # 2. 计算位置编码
        past_length = 0
        if past_key_values is not None:
            # 找到第一个 FullAttention 层来获取 past_length
            for layer_idx, layer in enumerate(self.layers):
                if hasattr(layer, 'self_attn') and past_key_values[layer_idx] is not None:
                    kv_cache = past_key_values[layer_idx]
                    if isinstance(kv_cache, tuple) and len(kv_cache) == 2:
                        past_length = kv_cache[0].shape[2]
                        break

        total_length = past_length + seq_length
        position_ids = torch.arange(past_length, total_length, dtype=torch.long, device=device)
        position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)

        cos, sin = self._compute_rope(position_ids, device)

        # 3. 生成 causal mask
        causal_mask = self._make_causal_mask(seq_length, total_length, device, hidden_states.dtype)

        # 4. 通过所有层
        new_past_key_values = [] if use_cache else None

        for layer_idx, layer in enumerate(self.layers):
            # 获取该层的 past
            layer_past = past_key_values[layer_idx] if past_key_values is not None else None

            # Layer forward
            hidden_states, new_layer_past = self._layer_forward(
                layer, hidden_states, cos, sin, causal_mask, attention_mask, layer_past, use_cache
            )

            if use_cache:
                new_past_key_values.append(new_layer_past)

        # 5. Final norm
        hidden_states = self.norm(hidden_states)

        # 6. LM head
        logits = self.lm_head(hidden_states)

        return logits, new_past_key_values

    def _layer_forward(self, layer, hidden_states, cos, sin, causal_mask, attention_mask, layer_past, use_cache):
        """单层前向传播"""
        # Pre-norm
        residual = hidden_states
        hidden_states = layer.input_layernorm(hidden_states)

        # Attention
        if layer.layer_type == "linear_attention":
            # LinearAttention: 使用 conv_state + recurrent_state
            conv_state = layer_past[0] if layer_past is not None else None
            recurrent_state = layer_past[1] if layer_past is not None else None

            hidden_states, new_cache = layer.linear_attn(
                hidden_states,
                attention_mask=attention_mask,
                conv_state=conv_state,
                recurrent_state=recurrent_state,
                use_cache=use_cache,
            )
        else:
            # FullAttention: 使用 KV cache
            hidden_states, new_cache = layer.self_attn(
                hidden_states,
                cos=cos,
                sin=sin,
                attention_mask=causal_mask,
                past_kv=layer_past,
                use_cache=use_cache,
            )

        hidden_states = residual + hidden_states

        # MLP
        residual = hidden_states
        hidden_states = layer.post_attention_layernorm(hidden_states)
        hidden_states = layer.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states, new_cache
```

#### 4.2 实现权重加载

```python
def load_weights(self, weights_iterator) -> set[str]:
    """加载 HuggingFace 权重"""
    loaded_params = set()

    for hf_name, tensor in weights_iterator:
        our_name = self._map_weight_name(hf_name)

        if our_name is None:
            continue

        try:
            param = self._get_parameter_by_name(our_name)
        except (AttributeError, KeyError):
            logger.warning(f"Parameter not found: {our_name} (from {hf_name})")
            continue

        if param.shape != tensor.shape:
            logger.warning(f"Shape mismatch for {our_name}: expected {param.shape}, got {tensor.shape}")
            continue

        param.data.copy_(tensor)
        loaded_params.add(our_name)

    return loaded_params

def _map_weight_name(self, hf_name: str) -> str | None:
    """HuggingFace → miniLLM 权重名称映射"""

    # 跳过视觉模块
    if "vision" in hf_name or "visual" in hf_name:
        return None

    # 去掉 "model." 前缀
    if hf_name.startswith("model."):
        hf_name = hf_name[6:]

    # 直接映射（大部分情况）
    name = hf_name

    # 特殊处理：layers.X.linear_attn.* 和 layers.X.self_attn.* 已经是正确的

    return name
```

### Phase 5: 测试和验证 (1-2h)

#### 5.1 基础测试

**文件**: `tests/test_qwen3_5_forward.py`

```python
import pytest
import torch
from minillm.model_loader import load_model

MODEL_PATH = "/path/to/Qwen3.5-0.8B"  # 需要用户提供

@pytest.fixture
def model():
    return load_model(MODEL_PATH, device="cuda")

def test_qwen3_5_forward_shape(model):
    """测试 forward 输出形状"""
    input_ids = torch.randint(0, 1000, (2, 10), device="cuda")

    with torch.no_grad():
        logits, _ = model(input_ids)

    assert logits.shape == (2, 10, 248320)

def test_qwen3_5_kv_cache(model):
    """测试 KV Cache"""
    input_ids = torch.randint(0, 1000, (1, 5), device="cuda")

    with torch.no_grad():
        # Prefill
        logits1, cache = model(input_ids, use_cache=True)

        # Decode
        next_token = torch.randint(0, 1000, (1, 1), device="cuda")
        logits2, cache = model(next_token, past_key_values=cache, use_cache=True)

    # 检查缓存结构
    assert len(cache) == 24

    # 检查 FullAttention 层的缓存
    full_attn_indices = [3, 7, 11, 15, 19, 23]
    for idx in full_attn_indices:
        assert cache[idx] is not None
        assert isinstance(cache[idx], tuple)
        assert len(cache[idx]) == 2
        k, v = cache[idx]
        assert k.shape[2] == 6  # 5 + 1

def test_qwen3_5_generation(model):
    """测试完整生成"""
    from minillm.tokenizer import TokenizerWrapper
    from minillm.generation import Generator, GenerationRequest

    tokenizer = TokenizerWrapper(MODEL_PATH)
    generator = Generator(model, device="cuda")

    prompt = "Hello, world!"
    prompt_ids = torch.tensor([tokenizer.encode(prompt)], device="cuda")

    request = GenerationRequest(
        prompt=prompt,
        prompt_token_ids=prompt_ids,
        max_tokens=20,
        temperature=0.0,
    )

    sequence = generator.generate(request)

    assert sequence.num_generated_tokens == 20
    assert sequence.finished
```

#### 5.2 与 HuggingFace 对比

```python
def test_qwen3_5_vs_huggingface(model):
    """对比与 HuggingFace 的输出"""
    from transformers import AutoModelForCausalLM

    hf_model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, trust_remote_code=True).cuda()

    input_ids = torch.randint(0, 1000, (1, 10), device="cuda")

    with torch.no_grad():
        our_logits, _ = model(input_ids)
        hf_logits = hf_model(input_ids).logits

    # 检查是否接近
    assert torch.allclose(our_logits, hf_logits, atol=1e-2, rtol=1e-2)
```

---

## 关键风险和缓解措施

### 风险 1: LinearAttention 实现复杂 🔴

**风险**: GatedDeltaNet 是一个复杂的状态空间模型，容易出错。

**缓解**:
1. 先实现简化版本（仅 recurrent，不支持 chunk）
2. 逐步与 HuggingFace 对比每个中间步骤
3. 参考 transformers 源码（已调研）
4. 如果实现困难，可以先跳过，只实现 FullAttention 层

### 风险 2: MRoPE 实现 🟡

**风险**: Multi-Resolution RoPE 的 interleaved 模式比较特殊。

**缓解**:
1. 纯文本模式下可以简化（只使用第一个 section）
2. 参考 transformers 的实现
3. 如果有问题，先用标准 RoPE 替代

### 风险 3: 缓存管理复杂 🟡

**风险**: 混合了 KV Cache、Conv State、Recurrent State。

**缓解**:
1. 使用 list 存储每层的缓存（灵活处理不同类型）
2. LinearAttention 缓存: `(conv_state, recurrent_state)`
3. FullAttention 缓存: `(k, v)`
4. 在 forward 中仔细区分

### 风险 4: 权重映射错误 🟡

**风险**: 321 个参数，容易遗漏或映射错误。

**缓解**:
1. 加载后打印所有未加载的参数
2. 对比参数总数
3. 逐层验证（print 每层加载的权重数量）

### 风险 5: 数值精度 🟢

**风险**: 与 HuggingFace 输出有差异。

**缓解**:
1. 使用相同的 dtype (float16/bfloat16)
2. 逐层对比输出
3. 检查 L2 norm、softmax 等关键操作

---

## 分阶段交付策略

### Milestone 1: 基础架构 (验收: 模型能加载)
- [ ] 扩展 ModelConfig
- [ ] 创建 Qwen3_5LMHeadModel 骨架
- [ ] 实现权重映射
- [ ] 测试: 模型能成功加载权重

### Milestone 2: FullAttention (验收: FullAttention 层输出正确)
- [ ] 实现 Qwen3_5RMSNorm
- [ ] 实现 Qwen3_5FullAttention
- [ ] 实现 MRoPE
- [ ] 测试: 单层 FullAttention forward

### Milestone 3: 简化版 LinearAttention (验收: 能生成文本)
- [ ] 实现 RMSNormGated
- [ ] 实现简化版 GatedDeltaNet (仅 recurrent)
- [ ] 测试: 完整 forward
- [ ] 测试: 能进行生成

### Milestone 4: 完整功能 (验收: 与 HuggingFace 对齐)
- [ ] 完善 LinearAttention (支持 prefill 优化)
- [ ] 实现完整缓存管理
- [ ] 测试: KV Cache 正确性
- [ ] 测试: 与 HuggingFace 输出对比

---

## 降级方案

如果 LinearAttention 实现困难，可以采用以下降级方案：

### 方案 A: 替换为 FullAttention
将所有 LinearAttention 层替换为 FullAttention。

**优点**: 实现简单，肯定能工作
**缺点**: 不是原始架构，性能和效果会有差异

### 方案 B: 调用 HuggingFace 实现
只实现 FullAttention，LinearAttention 层调用 transformers 的实现。

**优点**: 保证正确性
**缺点**: 依赖 transformers，不是纯 miniLLM 实现

### 方案 C: 仅支持 FullAttention 层推理
只在 FullAttention 层计算，LinearAttention 层直接返回输入。

**优点**: 可以测试基础架构
**缺点**: 完全无法正常工作

**建议**: 先尝试完整实现，如果卡住超过 2 小时，切换到方案 A。

---

## 参考资源

### 代码参考
- **HuggingFace transformers**: `.venv/lib/python3.12/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py`
- **现有 Qwen1 实现**: `minillm/models/qwen.py`

### 论文和文档
- **Gated Delta Rule**: 需要搜索相关论文（基于 Delta Net）
- **Qwen3.5 技术报告**: https://qwenlm.github.io/

### 模型下载
```bash
huggingface-cli download Qwen/Qwen3.5-0.8B --local-dir /path/to/save
```

---

## 总结

这是一个**高度复杂**的实现任务，主要挑战在于：
1. **LinearAttention (GatedDeltaNet)**: 全新的注意力机制，需要深入理解
2. **混合架构**: 两种不同的注意力层交替
3. **复杂缓存**: 三种不同的缓存类型
4. **特殊 RoPE**: MRoPE 的实现

**建议优先级**:
1. P0: 实现基础架构 + FullAttention（能跑起来）
2. P1: 实现简化版 LinearAttention（能正常生成）
3. P2: 优化 LinearAttention（性能和正确性）

**预估成功率**:
- 完整实现: 70% (取决于 LinearAttention)
- 基础功能: 95% (FullAttention 部分很成熟)
