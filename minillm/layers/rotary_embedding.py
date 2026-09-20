import torch
import torch.nn as nn


class RotaryEmbedding(nn.Module):
    """
    标准 RoPE (Rotary Position Embedding)，适用于 Qwen1, Llama 等

    实现基础的旋转位置编码，不包含 partial rotary 和 MRoPE
    """

    def __init__(
        self,
        dim: int,
        max_position_embeddings: int = 2048,
        base: float = 10000.0,
        device=None,
    ):
        """
        Args:
            dim: 注意力头的维度（head_dim）
            max_position_embeddings: 最大序列长度
            base: RoPE 的基础频率 theta
            device: 设备
        """
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base

        # 计算逆频率 inv_freq
        # inv_freq = 1 / (base^(2i/dim)) for i in [0, 2, 4, ..., dim-2]
        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, self.dim, 2, dtype=torch.float32) / self.dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _apply(self, fn, recurse=True):
        # inv_freq 必须始终保持 fp32：Module.to(dtype) 会连同非持久 buffer 一起降精度，
        # 而 cos/sin 由 inv_freq 在 forward 中算出，一旦降精度就不可逆。
        super()._apply(fn, recurse)
        self.inv_freq = self.inv_freq.float()
        return self

    @torch.no_grad()
    def forward(
        self, x: torch.Tensor, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        生成旋转位置编码的 cos 和 sin

        Args:
            x: 输入张量，用于确定 dtype 和 device
            position_ids: 位置 ID [batch, seq_len]

        Returns:
            (cos, sin): 余弦和正弦编码 [batch, seq_len, dim]
        """
        # inv_freq: [dim // 2]
        inv_freq_expanded = (
            self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        )
        position_ids_expanded = position_ids[:, None, :].float()

        # 计算频率：[batch, dim // 2, seq_len]
        device_type = x.device.type
        device_type = (
            device_type if isinstance(device_type, str) and device_type != "mps" else "cpu"
        )
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """
    将输入张量的后半部分旋转到前面并取反

    Args:
        x: [..., dim] 任意形状的输入

    Returns:
        旋转后的张量
    """
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    对 query 和 key 张量应用旋转位置编码（RoPE）

    Args:
        q: Query 张量 [batch, heads, seq_len, head_dim] 或 [batch, seq_len, heads, head_dim]
        k: Key 张量，形状同 q
        cos: 余弦部分 [batch, seq_len, rotary_dim]
        sin: 正弦部分 [batch, seq_len, rotary_dim]
        unsqueeze_dim: 在哪个维度上 unsqueeze cos/sin 以便广播
                      1 for [batch, heads, seq_len, head_dim]
                      2 for [batch, seq_len, heads, head_dim]

    Returns:
        (q_embed, k_embed): 应用 RoPE 后的 query 和 key
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)

    # 只对部分维度应用旋转（partial rotary）
    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]

    # 应用旋转编码
    q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)

    # 拼接回完整形状
    q_embed = torch.cat([q_embed, q_pass], dim=-1)
    k_embed = torch.cat([k_embed, k_pass], dim=-1)

    return q_embed, k_embed


class Qwen3_5TextRotaryEmbedding(nn.Module):
    """
    Qwen3.5 文本模型的旋转位置编码（RoPE）

    支持 partial rotary（只对部分维度应用旋转）和 MRoPE（多分辨率 RoPE）
    """

    def __init__(
        self,
        dim: int,
        max_position_embeddings: int = 32768,
        base: float = 10000.0,
        partial_rotary_factor: float = 0.25,
        device=None,
    ):
        """
        Args:
            dim: 注意力头的维度（head_dim）
            max_position_embeddings: 最大序列长度
            base: RoPE 的基础频率 theta
            partial_rotary_factor: 应用旋转的维度比例（0.25 表示只对 25% 的维度应用旋转）
            device: 设备
        """
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        self.partial_rotary_factor = partial_rotary_factor

        # 计算旋转维度
        self.rotary_dim = int(dim * partial_rotary_factor)

        # 计算逆频率 inv_freq
        # inv_freq = 1 / (base^(2i/dim)) for i in [0, 2, 4, ..., rotary_dim-2]
        inv_freq = 1.0 / (
            self.base
            ** (torch.arange(0, self.rotary_dim, 2, dtype=torch.float32) / self.rotary_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # MRoPE section（用于多模态，文本模型中主要使用第一个维度）
        self.mrope_section = [11, 11, 10]  # [T, H, W] 分段

    def _apply(self, fn, recurse=True):
        # 同 RotaryEmbedding：inv_freq 必须保持 fp32
        super()._apply(fn, recurse)
        self.inv_freq = self.inv_freq.float()
        return self

    @torch.no_grad()
    def forward(
        self, x: torch.Tensor, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        生成旋转位置编码的 cos 和 sin

        Args:
            x: 输入张量，用于确定 dtype 和 device
            position_ids: 位置 ID [batch, seq_len] 或 [3, batch, seq_len] (MRoPE)

        Returns:
            (cos, sin): 余弦和正弦编码 [batch, seq_len, rotary_dim]
        """
        # 处理 MRoPE 的情况（3D position_ids）
        if position_ids.ndim == 2:
            # 标准情况：[batch, seq_len]
            # 扩展为 [3, batch, seq_len] 用于 MRoPE（但只使用第一个维度）
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

        # inv_freq: [rotary_dim // 2]
        # 扩展为 [3, batch, rotary_dim // 2, 1]
        inv_freq_expanded = (
            self.inv_freq[None, None, :, None]
            .float()
            .expand(3, position_ids.shape[1], -1, 1)
            .to(x.device)
        )

        # position_ids: [3, batch, seq_len] -> [3, batch, 1, seq_len]
        position_ids_expanded = position_ids[:, :, None, :].float()

        # 计算频率：[3, batch, rotary_dim // 2, seq_len]
        freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(2, 3)

        # 应用 MRoPE 交错（主要用于多模态，文本模型影响较小）
        freqs = self.apply_interleaved_mrope(freqs, self.mrope_section)

        # 拼接得到完整的旋转频率
        emb = torch.cat((freqs, freqs), dim=-1)  # [batch, seq_len, rotary_dim]

        # 计算 cos 和 sin
        cos = emb.cos()
        sin = emb.sin()

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

    def apply_interleaved_mrope(
        self, freqs: torch.Tensor, mrope_section: list[int]
    ) -> torch.Tensor:
        """
        应用交错的多分辨率 RoPE（MRoPE）

        将频率布局从分块的 [TTT...HHH...WWW] 重组为交错的 [THWTHWTHW...TT]

        Args:
            freqs: [3, batch, seq_len, rotary_dim // 2]
            mrope_section: [T_len, H_len, W_len] 每个维度的分段长度

        Returns:
            freqs_t: [batch, seq_len, rotary_dim // 2]
        """
        freqs_t = freqs[0].clone()  # 从 T 维度开始

        # 交错 H 和 W 维度
        for dim, offset in enumerate((1, 2), start=1):  # H, W
            length = mrope_section[dim] * 3
            idx = slice(offset, length, 3)
            freqs_t[..., idx] = freqs[dim, ..., idx]

        return freqs_t
