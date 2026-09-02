import torch
import torch.nn as nn
import torch.nn.functional as F

# 激活函数映射
ACT2FN = {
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
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str = "silu",
        bias: bool = False,
    ):
        """
        Args:
            hidden_size: 输入/输出维度
            intermediate_size: 中间层维度（通常是 hidden_size 的 2.5-4 倍）
            hidden_act: 激活函数名称 ("silu", "gelu", "relu", "gelu_new")
            bias: 是否在线性层中使用 bias
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size

        # 三个线性层
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=bias)

        # 激活函数
        if hidden_act not in ACT2FN:
            raise ValueError(
                f"Unsupported activation: {hidden_act}. " f"Supported: {list(ACT2FN.keys())}"
            )
        self.act_fn = ACT2FN[hidden_act]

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
