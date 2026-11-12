from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from minivllm.distributed.tp_layers import ColumnParallelLinear, RowParallelLinear
from minivllm.triton_ops import swiglu as _triton_swiglu
from minivllm.triton_ops.switch import use_triton_ops

# 激活函数映射
ACT2FN: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "silu": F.silu,
    "gelu": F.gelu,
    "relu": F.relu,
    "gelu_new": lambda x: F.gelu(x, approximate="tanh"),
}


class SwiGLU_MLP(nn.Module):
    """
    标准 SwiGLU MLP，适用于 Qwen1/3.5, Llama 等

    Architecture: output = down_proj(act(gate_proj(x)) * up_proj(x))

    这是现代 LLM 中最常用的 MLP 结构，使用门控线性单元（Gated Linear Unit）

    张量并行：``gate_proj`` / ``up_proj`` 按输出维切（列并行），
    ``down_proj`` 按输入维切（行并行）并由层内 all-reduce 归约。
    因为 ``act(gate) * up`` 是逐元素运算，两边的列并行切片天然对齐，
    所以 gate/up 与 down 之间**不需要任何通信**。
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str = "silu",
        bias: bool = False,
        parallel: bool = True,
    ):
        """
        Args:
            hidden_size: 输入/输出维度
            intermediate_size: 中间层维度（通常是 hidden_size 的 2.5-4 倍）
            hidden_act: 激活函数名称 ("silu", "gelu", "relu", "gelu_new")
            bias: 是否在线性层中使用 bias
            parallel: 是否接入张量并行。False 时用普通 ``nn.Linear``——
                权重不切分，逐 rank 完整复制（Qwen3.5 这类尚未接入 TP 的模型用）
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size

        # 三个线性层。down_proj 的 all-reduce 在 RowParallelLinear 内部完成，
        # 因此本层无需显式调用集合通信。
        if parallel:
            gate_up_cls: type[nn.Module] = ColumnParallelLinear
            down_cls: type[nn.Module] = RowParallelLinear
        else:
            gate_up_cls = down_cls = nn.Linear

        self.gate_proj = gate_up_cls(self.hidden_size, self.intermediate_size, bias=bias)
        self.up_proj = gate_up_cls(self.hidden_size, self.intermediate_size, bias=bias)
        self.down_proj = down_cls(self.intermediate_size, self.hidden_size, bias=bias)

        # 激活函数
        if hidden_act not in ACT2FN:
            raise ValueError(
                f"Unsupported activation: {hidden_act}. Supported: {list(ACT2FN.keys())}"
            )
        self.act_fn = ACT2FN[hidden_act]

        # Triton 的融合 kernel 只实现了 SiLU 分支，其余激活必须走 torch
        self._has_fused_activation = hidden_act == "silu"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, seq_len, hidden_size]

        Returns:
            output: [batch, seq_len, hidden_size]
        """
        gate_output = self.gate_proj(x)
        up_output = self.up_proj(x)

        # SwiGLU: act(gate) * up
        if self._has_fused_activation and use_triton_ops() and gate_output.is_cuda:
            intermediate = _triton_swiglu(gate_output, up_output)
        else:
            intermediate = self.act_fn(gate_output) * up_output

        # 下投影
        return self.down_proj(intermediate)
