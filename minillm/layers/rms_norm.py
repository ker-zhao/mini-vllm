import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """
    标准 RMSNorm (Root Mean Square Layer Normalization)

    适用于 Qwen1, Llama 等模型
    weight 初始化为 1
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        """计算 RMS 归一化"""
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        """
        Args:
            x: [..., dim] 任意形状的输入

        Returns:
            output: 与输入相同形状的归一化结果
        """
        output = self._norm(x.float())
        return output.type_as(x) * self.weight

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.eps}"


class Qwen3_5RMSNorm(nn.Module):
    """
    Qwen3.5 RMSNorm 实现

    与标准 RMSNorm 的区别：
    - weight 初始化为 0（而非 1）
    - 计算时使用 (1.0 + weight)
    - 先乘 weight 再转换类型：(x * w).to(dtype)，而非 x.to(dtype) * w
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def _norm(self, x):
        """计算 RMS 归一化"""
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        """
        Args:
            x: [..., dim] 任意形状的输入

        Returns:
            output: 与输入相同形状的归一化结果
        """
        output = self._norm(x.float())
        # 注意：Qwen3.5 使用 (x * w).to(dtype)，而 Llama 使用 x.to(dtype) * w
        output = output * (1.0 + self.weight.float())
        return output.type_as(x)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.eps}"
