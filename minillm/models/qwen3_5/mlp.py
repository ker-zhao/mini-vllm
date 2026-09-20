from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from minillm.config.qwen3_5_config import Qwen3_5Config

# 激活函数映射
ACT2FN: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "silu": F.silu,
    "gelu": F.gelu,
    "relu": F.relu,
    "gelu_new": lambda x: F.gelu(x, approximate="tanh"),
}


class Qwen3_5MLP(nn.Module):
    """
    Qwen3.5 的 MLP 层（SwiGLU 架构）

    使用门控线性单元：output = down_proj(act(gate_proj(x)) * up_proj(x))
    """

    def __init__(self, config: Qwen3_5Config, intermediate_size: int | None = None):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = intermediate_size or config.intermediate_size

        # 三个线性层
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

        # 激活函数
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, seq_len, hidden_size]

        Returns:
            output: [batch, seq_len, hidden_size]
        """
        # SwiGLU: act(gate) * up
        gate_output = self.act_fn(self.gate_proj(x))
        up_output = self.up_proj(x)
        intermediate = gate_output * up_output

        # 下投影
        return self.down_proj(intermediate)
