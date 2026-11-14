"""可复用的 Triton 算子（纯推理，仅前向）

这里只放**与模型结构无关的标准算子**；PagedAttention 相关的 kernel 位于
``minivllm.attention``。

每个算子的 torch 参考实现在 ``minivllm.layers`` 中，两者应保持数值等价：

- :func:`rms_norm`  ←→ ``minivllm.layers.rms_norm.RMSNorm``
- :func:`apply_rope` ←→ ``minivllm.layers.rotary_embedding.apply_rotary_pos_emb``
- :func:`swiglu`    ←→ ``minivllm.layers.mlp.SwiGLU_MLP``
"""

from .rms_norm import fused_add_rms_norm, rms_norm
from .rope import apply_rope
from .swiglu import swiglu

__all__ = [
    "apply_rope",
    "fused_add_rms_norm",
    "rms_norm",
    "swiglu",
]
