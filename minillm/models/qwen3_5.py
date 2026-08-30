import math
from collections.abc import Generator

import torch
import torch.nn as nn
from torch.nn import functional

from ..config.model_config import ModelConfig
from ..utils.logger import init_logger
from . import register_model
from .base_model import BaseModel

logger = init_logger(__name__)


class Qwen35RMSNorm(nn.Module):
    """Qwen3.5的RMSNorm（与Qwen1略有不同）

    Qwen3.5使用 (1.0 + weight) 而不是直接使用 weight
    并且初始化为0而不是1
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))  # 注意：初始化为0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x = x.float()
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        # Qwen3.5: (1.0 + weight) 而不是直接 weight
        x = x * (1.0 + self.weight.float())
        return x.to(input_dtype)


class Qwen35RMSNormGated(nn.Module):
    """门控的RMSNorm，用于LinearAttention"""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden_states: [batch*seq, num_heads, head_dim]
            gate: [batch*seq, num_heads, head_dim]
        """
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.float()

        # RMS归一化
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.eps)

        # 应用权重
        hidden_states = self.weight * hidden_states.to(input_dtype)

        # 门控（使用SiLU激活）
        hidden_states = hidden_states * functional.silu(gate.float())

        return hidden_states.to(input_dtype)


class Qwen35MLP(nn.Module):
    """Qwen3.5的MLP（SwiGLU）"""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size

        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SwiGLU: down_proj(silu(gate_proj(x)) * up_proj(x))
        return self.down_proj(functional.silu(self.gate_proj(x)) * self.up_proj(x))


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """旋转张量的一半维度"""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """应用旋转位置编码

    Args:
        q, k: [batch, num_heads, seq, head_dim]
        cos, sin: [batch, seq, rotary_dim]

    Returns:
        q_embed, k_embed
    """
    # cos, sin: [batch, seq, rotary_dim] -> [batch, 1, seq, rotary_dim]
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)

    # 处理partial rotary（只旋转部分维度）
    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]

    # 应用旋转
    q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)

    # 拼接未旋转部分
    q_embed = torch.cat([q_embed, q_pass], dim=-1)
    k_embed = torch.cat([k_embed, k_pass], dim=-1)

    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """GQA: 扩展KV头以匹配Q头数量"""
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class Qwen35FullAttention(nn.Module):
    """Qwen3.5的FullAttention（带门控和Q/K归一化）"""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads or config.num_attention_heads
        self.head_dim = config.head_dim or (config.hidden_size // config.num_attention_heads)
        self.num_kv_groups = self.num_heads // self.num_kv_heads

        # Q投影：2x维度（query + gate）
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim * 2, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

        # Q/K归一化
        self.q_norm = Qwen35RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen35RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        batch_size, seq_length, _ = hidden_states.shape

        # 1. QKV投影
        q_gate = self.q_proj(hidden_states)  # [batch, seq, num_heads * head_dim * 2]
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        # 2. 拆分Q和gate
        q_gate = q_gate.view(batch_size, seq_length, self.num_heads, self.head_dim * 2)
        q, gate = q_gate.chunk(2, dim=-1)
        # gate: [batch, seq, num_heads, head_dim]

        # 3. Reshape为multi-head格式
        q = q.transpose(1, 2)  # [batch, num_heads, seq, head_dim]
        k = k.view(batch_size, seq_length, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_length, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # 4. Q/K归一化
        q = self.q_norm(q)
        k = self.k_norm(k)

        # 5. 应用RoPE
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # 6. 处理KV Cache
        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        new_past_kv = (k, v) if use_cache else None

        # 7. GQA: 扩展KV
        k = repeat_kv(k, self.num_kv_groups)
        v = repeat_kv(v, self.num_kv_groups)

        # 8. Attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores + attention_mask
        attn_weights = functional.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        attn_out = torch.matmul(attn_weights, v)

        # 9. Reshape
        attn_out = attn_out.transpose(1, 2).contiguous()
        attn_out = attn_out.view(batch_size, seq_length, self.num_heads * self.head_dim)

        # 10. 门控
        # gate: [batch, seq, num_heads, head_dim] -> [batch, seq, num_heads * head_dim]
        gate = gate.reshape(batch_size, seq_length, self.num_heads * self.head_dim)
        attn_out = attn_out * torch.sigmoid(gate)

        # 11. 输出投影
        output = self.o_proj(attn_out)

        return output, new_past_kv


def gated_delta_rule_recurrent(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    use_qk_l2norm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """循环版本的Gated Delta Rule（用于decode阶段）

    参考 HuggingFace 的 torch_recurrent_gated_delta_rule 实现

    Args:
        q: [batch, num_heads, seq, k_dim]
        k: [batch, num_heads, seq, k_dim]
        v: [batch, num_heads, seq, v_dim]
        g: [batch, num_heads, seq] - 衰减因子
        beta: [batch, num_heads, seq] - 更新门
        initial_state: [batch, num_heads, k_dim, v_dim] - 初始状态
        use_qk_l2norm: 是否对Q和K做L2归一化

    Returns:
        out: [batch, num_heads, seq, v_dim]
        final_state: [batch, num_heads, k_dim, v_dim]
    """
    initial_dtype = q.dtype

    # L2 归一化（如果需要）
    if use_qk_l2norm:
        # HuggingFace 的 l2norm 实现
        q = q / torch.sqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6)
        k = k / torch.sqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)

    # HF 做 transpose(1, 2)：[batch, num_heads, seq, dim] -> [batch, seq, num_heads, dim]
    q = q.transpose(1, 2).contiguous().float()
    k = k.transpose(1, 2).contiguous().float()
    v = v.transpose(1, 2).contiguous().float()
    beta = beta.transpose(1, 2).contiguous().float()
    g = g.transpose(1, 2).contiguous().float()

    # 注意：HF 代码中变量名是错的！实际维度是 [batch, seq, num_heads, dim]
    # 但他们写成了 batch_size, num_heads, sequence_length, k_head_dim = key.shape
    # 所以他们的 "num_heads" 实际是 seq_len，"sequence_length" 实际是 num_heads
    # 我们按实际维度来：
    batch_size, seq_len, num_heads, k_dim = k.shape
    v_dim = v.shape[-1]
    device = q.device

    # 缩放
    scale = 1.0 / (k_dim**0.5)
    q = q * scale

    # 初始化输出和状态
    # HF 的代码：torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim)
    # 由于变量名混乱，实际是：torch.zeros(batch, seq, k_dim, v_dim)
    core_attn_out = torch.zeros(
        batch_size, seq_len, num_heads, v_dim, dtype=torch.float32, device=device
    )

    if initial_state is None:
        # HF 的代码：torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim)
        # 实际是：torch.zeros(batch, seq, k_dim, v_dim) - 这不对！
        # 应该是每个时间步都有一个状态，所以是 [batch, seq, k_dim, v_dim]？
        # 不对，递归状态应该是 [batch, num_heads, k_dim, v_dim]
        # 让我们完全按照 HF 的错误变量名来：
        last_recurrent_state = torch.zeros(
            batch_size, seq_len, k_dim, v_dim, dtype=torch.float32, device=device
        )
    else:
        last_recurrent_state = initial_state.float()

    # 逐步处理 - HF 用 sequence_length 但实际是 num_heads
    # HF: for i in range(sequence_length) 实际是 for i in range(num_heads)
    # 不对！让我重新看 HF 代码中 sequence_length 的实际值
    # HF 变量：batch_size=1, num_heads=3, sequence_length=16
    # 实际值：batch=1, seq=3, num_heads=16
    # 所以 HF 的 sequence_length 实际是 num_heads！
    for i in range(num_heads):  # HF 的 sequence_length 实际是 num_heads
        # HF: query[:, :, i] 实际索引是 [batch, seq, i] 其中 i 遍历 num_heads
        q_t = q[:, :, i]  # [batch, seq, k_dim]
        k_t = k[:, :, i]  # [batch, seq, k_dim]
        v_t = v[:, :, i]  # [batch, seq, v_dim]
        g_t = g[:, :, i].exp().unsqueeze(-1).unsqueeze(-1)  # [batch, seq, 1, 1]
        beta_t = beta[:, :, i].unsqueeze(-1)  # [batch, seq, 1]

        # 应用衰减
        last_recurrent_state = last_recurrent_state * g_t

        # 计算记忆值
        kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)

        # Delta Rule 更新
        delta = (v_t - kv_mem) * beta_t
        last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)

        # 计算输出
        core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)

    # HF 最后做 transpose(1, 2)：[batch, seq, num_heads, v_dim] -> [batch, num_heads, seq, v_dim]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    last_recurrent_state = last_recurrent_state.to(initial_dtype)

    return core_attn_out, last_recurrent_state


def gated_delta_rule_chunk(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Chunk版本的Gated Delta Rule（用于prefill阶段）

    参考 HuggingFace 的 torch_chunk_gated_delta_rule 实现

    Args:
        q: [batch, num_heads, seq, k_dim]
        k: [batch, num_heads, seq, k_dim]
        v: [batch, num_heads, seq, v_dim]
        g: [batch, num_heads, seq] - 衰减因子
        beta: [batch, num_heads, seq] - 更新门
        chunk_size: chunk大小，默认64
        initial_state: [batch, num_heads, k_dim, v_dim] - 初始状态
        output_final_state: 是否输出最终状态
        use_qk_l2norm: 是否对Q和K做L2归一化

    Returns:
        out: [batch, seq, num_heads, v_dim]
        final_state: [batch, num_heads, k_dim, v_dim] or None
    """
    initial_dtype = q.dtype

    # L2 归一化
    if use_qk_l2norm:
        q = q / torch.sqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6)
        k = k / torch.sqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)

    # 转换为 float32 并调整维度：[batch, num_heads, seq, dim] -> [batch, seq, num_heads, dim]
    q = q.transpose(1, 2).contiguous().to(torch.float32)
    k = k.transpose(1, 2).contiguous().to(torch.float32)
    v = v.transpose(1, 2).contiguous().to(torch.float32)
    beta = beta.transpose(1, 2).contiguous().to(torch.float32)
    g = g.transpose(1, 2).contiguous().to(torch.float32)

    batch_size, sequence_length, num_heads, k_head_dim = k.shape
    v_head_dim = v.shape[-1]

    # Padding 到 chunk_size 的倍数（padding 在 sequence_length 维度）
    # 当前形状：[batch, seq, num_heads, dim]，需要在 seq 维度 padding
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    q = functional.pad(q, (0, 0, 0, 0, 0, pad_size))  # pad on seq dimension
    k = functional.pad(k, (0, 0, 0, 0, 0, pad_size))
    v = functional.pad(v, (0, 0, 0, 0, 0, pad_size))
    beta = functional.pad(beta, (0, 0, 0, pad_size))  # [batch, seq, num_heads]
    g = functional.pad(g, (0, 0, 0, pad_size))
    total_sequence_length = sequence_length + pad_size

    # 缩放 query
    scale = 1 / (q.shape[-1] ** 0.5)
    q = q * scale

    # 计算 beta 加权的 k 和 v
    v_beta = v * beta.unsqueeze(-1)
    k_beta = k * beta.unsqueeze(-1)

    # Reshape 到 chunks: [batch, seq, num_heads, dim] -> [batch, num_heads, num_chunks, chunk_size, dim]
    # 需要先把 num_heads 移到前面
    query = q.transpose(1, 2).reshape(batch_size, num_heads, -1, chunk_size, k_head_dim)
    key = k.transpose(1, 2).reshape(batch_size, num_heads, -1, chunk_size, k_head_dim)
    value = v.transpose(1, 2).reshape(batch_size, num_heads, -1, chunk_size, v_head_dim)
    k_beta = k_beta.transpose(1, 2).reshape(batch_size, num_heads, -1, chunk_size, k_head_dim)
    v_beta = v_beta.transpose(1, 2).reshape(batch_size, num_heads, -1, chunk_size, v_head_dim)
    g = g.transpose(1, 2).reshape(batch_size, num_heads, -1, chunk_size)

    # 创建上三角 mask
    mask = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device), diagonal=0
    )

    # === Chunk decay computation ===
    # 累积衰减
    g = g.cumsum(dim=-1)
    # 计算 decay mask: exp(g[i] - g[j]) for i >= j
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()

    # 计算 intra-chunk attention
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)

    # 应用 Woodbury identity (迭代计算逆矩阵)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)

    # 加上单位矩阵
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)

    # 计算 intra-chunk 的值
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))

    # 初始化递归状态
    last_recurrent_state = (
        torch.zeros(
            batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device
        )
        if initial_state is None
        else initial_state.to(value)
    )

    core_attn_out = torch.zeros_like(value)
    mask = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device), diagonal=1
    )

    # === 处理每个 chunk ===
    for i in range(total_sequence_length // chunk_size):
        q_i = query[:, :, i]  # [batch, num_heads, chunk_size, k_dim]
        k_i = key[:, :, i]  # [batch, num_heads, chunk_size, k_dim]
        v_i = value[:, :, i]  # [batch, num_heads, chunk_size, v_dim]

        # Inter-chunk attention
        attn = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]

        # 从上一个 chunk 的状态中读取值
        v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
        v_new = v_i - v_prime

        # 计算当前 chunk 的输出
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new

        # 更新递归状态
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )

    # 处理输出
    if not output_final_state:
        last_recurrent_state = None

    # Reshape 回原始形状
    core_attn_out = core_attn_out.reshape(
        core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1]
    )
    # 去掉 padding
    core_attn_out = core_attn_out[:, :, :sequence_length]
    # 转换维度: [batch, num_heads, seq, dim] -> [batch, seq, num_heads, dim]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)

    return core_attn_out, last_recurrent_state


class Qwen35LinearAttention(nn.Module):
    """Qwen3.5的LinearAttention (GatedDeltaNet)"""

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

        # 状态空间参数（buffer）
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        a_init = torch.empty(self.num_v_heads).uniform_(0.01, 16)
        self.A_log = nn.Parameter(torch.log(a_init))

        # 归一化和输出
        self.norm = Qwen35RMSNormGated(self.v_head_dim, eps=config.rms_norm_eps)
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        conv_state: torch.Tensor | None = None,
        recurrent_state: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor | None, torch.Tensor | None]]:
        batch_size, seq_len, _ = hidden_states.shape

        # 1. 投影
        qkv = self.in_proj_qkv(hidden_states)  # [batch, seq, conv_dim]
        z = self.in_proj_z(hidden_states)  # [batch, seq, value_dim]
        b = self.in_proj_b(hidden_states)  # [batch, seq, num_v_heads]
        a = self.in_proj_a(hidden_states)  # [batch, seq, num_v_heads]

        # 2. Conv1d（需要转置）
        qkv = qkv.transpose(1, 2)  # [batch, conv_dim, seq]

        if conv_state is not None and seq_len == 1:
            # Decode阶段：使用conv_state
            qkv_with_state = torch.cat([conv_state, qkv], dim=-1)
            qkv = functional.conv1d(
                qkv_with_state, self.conv1d.weight, padding=0, groups=self.conv_dim
            )
            qkv = qkv[:, :, -1:]  # 只保留最后一个
            new_conv_state = qkv_with_state[:, :, -(self.conv_kernel_size - 1) :]
        else:
            # Prefill阶段
            qkv = functional.conv1d(
                qkv, self.conv1d.weight, padding=self.conv_kernel_size - 1, groups=self.conv_dim
            )
            qkv = qkv[:, :, :seq_len]  # 裁剪到原长度
            new_conv_state = qkv[:, :, -(self.conv_kernel_size - 1) :] if use_cache else None

        qkv = qkv.transpose(1, 2)  # [batch, seq, conv_dim]

        # 3. 拆分QKV
        q, k, v = torch.split(qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)

        # 4. Reshape为multi-head
        q = q.view(batch_size, seq_len, self.num_k_heads, self.k_head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_k_heads, self.k_head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_v_heads, self.v_head_dim).transpose(1, 2)
        z = z.view(batch_size, seq_len, self.num_v_heads, self.v_head_dim)

        # 5. 计算beta和g
        beta = torch.sigmoid(b).transpose(1, 2)  # [batch, num_v_heads, seq]
        g = -self.A_log.float().exp() * functional.softplus(a.float() + self.dt_bias)
        g = g.transpose(1, 2)  # [batch, num_v_heads, seq]

        # 6. 如果k_heads != v_heads，需要扩展
        if self.num_v_heads != self.num_k_heads:
            repeat_factor = self.num_v_heads // self.num_k_heads
            q = q.repeat_interleave(repeat_factor, dim=1)
            k = k.repeat_interleave(repeat_factor, dim=1)

        # 7. Gated Delta Rule
        # 注意：HuggingFace 在 seq_len > 1 时使用 chunk 版本，seq_len == 1 时使用 recurrent 版本
        if seq_len == 1:
            # Decode 阶段：使用我们的 recurrent 实现
            # recurrent 返回 [batch, num_heads, seq, head_dim]
            core_attn_out, new_recurrent_state = gated_delta_rule_recurrent(
                q, k, v, g, beta, initial_state=recurrent_state, use_qk_l2norm=True
            )
            # 转换为 [batch, seq, num_heads, head_dim]
            core_attn_out = core_attn_out.transpose(1, 2).contiguous()
        else:
            # Prefill 阶段：使用我们的 chunk 实现
            # chunk 返回 [batch, seq, num_heads, head_dim]
            core_attn_out, new_recurrent_state = gated_delta_rule_chunk(
                q,
                k,
                v,
                g,
                beta,
                chunk_size=64,
                initial_state=recurrent_state,
                output_final_state=use_cache,
                use_qk_l2norm=True,
            )

        # 8. Reshape - core_attn_out 和 z 都是 [batch, seq, num_heads, head_dim]
        core_attn_out = core_attn_out.reshape(
            -1, self.v_head_dim
        )  # [batch*seq*num_v_heads, v_head_dim]
        z = z.reshape(-1, self.v_head_dim)  # [batch*seq*num_v_heads, v_head_dim]

        # 9. 门控归一化
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, self.value_dim)

        # 10. 输出投影
        output = self.out_proj(core_attn_out)

        new_cache = (new_conv_state, new_recurrent_state) if use_cache else (None, None)

        return output, new_cache


@register_model("Qwen3_5ForConditionalGeneration")
class Qwen35LMHeadModel(BaseModel):
    """Qwen3.5模型（混合注意力架构）

    支持 Qwen3.5-0.8B 等模型，包含：
    - LinearAttention (GatedDeltaNet) 层
    - FullAttention 层
    - Multi-Resolution RoPE (MRoPE)
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # Embedding
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)

        # Transformer层（混合）
        self.layers = nn.ModuleList(
            [self._build_layer(config, i) for i in range(config.num_hidden_layers)]
        )

        # Final norm
        self.norm = Qwen35RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # LM head
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # 可能共享权重
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        # 初始化RoPE
        self._init_rope(config)

    def _build_layer(self, config: ModelConfig, layer_idx: int) -> nn.Module:
        """构建单层（LinearAttention或FullAttention）"""
        layer = nn.Module()

        layer_type = config.layer_types[layer_idx]

        if layer_type == "linear_attention":
            layer.linear_attn = Qwen35LinearAttention(config)
        elif layer_type == "full_attention":
            layer.self_attn = Qwen35FullAttention(config)
        else:
            raise ValueError(f"Unknown layer type: {layer_type}")

        # MLP（所有层共享）
        layer.mlp = Qwen35MLP(config)

        # LayerNorm
        layer.input_layernorm = Qwen35RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        layer.post_attention_layernorm = Qwen35RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # 记录类型 (mypy: ignore dynamic attribute)
        layer.layer_type = layer_type  # type: ignore[assignment]

        return layer

    def _init_rope(self, config: ModelConfig):
        """初始化RoPE参数"""
        # 获取RoPE参数
        rope_params = config.rope_parameters or {}
        self.rope_theta = rope_params.get("rope_theta", config.rope_theta)
        self.partial_rotary_factor = rope_params.get("partial_rotary_factor", 1.0)
        self.mrope_section = rope_params.get("mrope_section", [16, 16, 0])  # 默认值

        # 计算head_dim和rotary_dim
        self.head_dim = config.head_dim or (config.hidden_size // config.num_attention_heads)
        self.rotary_dim = int(self.head_dim * self.partial_rotary_factor)

        # 预计算inv_freq
        inv_freq = 1.0 / (
            self.rope_theta
            ** (torch.arange(0, self.rotary_dim, 2, dtype=torch.float32) / self.rotary_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _compute_rope(
        self, position_ids: torch.Tensor, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """计算RoPE的cos和sin

        对于纯文本，使用简化的MRoPE（只使用第一个section）

        Args:
            position_ids: [batch, seq]

        Returns:
            cos, sin: [batch, seq, rotary_dim]
        """
        # 纯文本模式：position_ids是1D的序列位置
        # MRoPE需要3D: [T, H, W]，但纯文本只有T
        # 我们扩展为3D: [[T, T, T, ...], [0, 0, 0, ...], [0, 0, 0, ...]]
        # 形状: [3, batch, seq]
        batch_size, seq_len = position_ids.shape

        # 扩展为3D
        position_ids_3d = position_ids[None, ...].expand(3, batch_size, seq_len)  # [3, batch, seq]

        # inv_freq: [rotary_dim // 2]
        # 扩展为 [3, 1, rotary_dim // 2]
        inv_freq_expanded = self.inv_freq[None, None, :].expand(3, 1, -1).to(device)

        # position_ids_3d: [3, batch, seq] -> [3, batch, seq, 1]
        # freqs: [3, batch, seq, rotary_dim // 2]
        freqs = torch.einsum("ibs,ikd->ibsd", position_ids_3d.float(), inv_freq_expanded)

        # 应用MRoPE的interleaved模式
        freqs = self._apply_mrope_interleaved(freqs)  # [batch, seq, rotary_dim // 2]

        # 生成cos和sin
        emb = torch.cat([freqs, freqs], dim=-1)  # [batch, seq, rotary_dim]
        cos = emb.cos()
        sin = emb.sin()

        return cos, sin

    def _apply_mrope_interleaved(self, freqs: torch.Tensor) -> torch.Tensor:
        """应用MRoPE的interleaved模式

        将频率从分块布局 [TTT...HHH...WWW] 重组为交错布局 [THWTHWTHW...TT]

        Args:
            freqs: [3, batch, seq, rotary_dim // 2]

        Returns:
            freqs_t: [batch, seq, rotary_dim // 2]
        """
        freqs_t = freqs[0]  # 先取T维度: [batch, seq, rotary_dim // 2]

        # 将H和W维度交错插入
        for dim, offset in enumerate((1, 2), start=1):
            length = self.mrope_section[dim] * 3
            if length > 0 and length <= freqs_t.shape[-1]:
                idx = slice(offset, length, 3)
                freqs_t[..., idx] = freqs[dim, ..., idx]

        return freqs_t

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: list[tuple] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, list[tuple] | None]:
        """完整的前向传播

        Args:
            input_ids: [batch_size, seq_length]
            attention_mask: [batch_size, seq_length] 可选
            past_key_values: 每层的缓存
                - FullAttention层: (k, v) tuple
                - LinearAttention层: (conv_state, recurrent_state) tuple
            use_cache: 是否返回缓存

        Returns:
            logits: [batch_size, seq_length, vocab_size]
            new_past_key_values: 更新后的缓存 (如果 use_cache=True)
        """
        batch_size, seq_length = input_ids.shape
        device = input_ids.device

        # 1. Embedding
        hidden_states = self.embed_tokens(input_ids)

        # 2. 计算位置编码
        past_length = 0
        if past_key_values is not None:
            # 从第一个FullAttention层获取past_length
            for layer_idx, layer in enumerate(self.layers):
                if hasattr(layer, "self_attn") and past_key_values[layer_idx] is not None:
                    kv_cache = past_key_values[layer_idx]
                    if (
                        isinstance(kv_cache, tuple)
                        and len(kv_cache) == 2
                        and kv_cache[0] is not None
                    ):
                        # FullAttention的cache
                        past_length = kv_cache[0].shape[2]
                        break

        total_length = past_length + seq_length
        position_ids = torch.arange(past_length, total_length, dtype=torch.long, device=device)
        position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)

        cos, sin = self._compute_rope(position_ids, device)

        # 3. 生成causal mask
        causal_mask = self._make_causal_mask(seq_length, total_length, device, hidden_states.dtype)

        # 4. 处理attention_mask（如果提供）
        if attention_mask is not None:
            # 转换为4D: [batch, 1, 1, seq]
            attention_mask = attention_mask[:, None, None, :]
            attention_mask = (1.0 - attention_mask) * torch.finfo(hidden_states.dtype).min
            # 合并到causal_mask
            causal_mask = causal_mask + attention_mask

        # 5. 通过所有层
        new_past_key_values = [] if use_cache else None

        for layer_idx, layer in enumerate(self.layers):
            # 获取该层的past
            layer_past = past_key_values[layer_idx] if past_key_values is not None else None

            # Layer forward
            hidden_states, new_layer_past = self._layer_forward(
                layer, hidden_states, cos, sin, causal_mask, attention_mask, layer_past, use_cache
            )

            if use_cache:
                new_past_key_values.append(new_layer_past)

        # 6. Final norm
        hidden_states = self.norm(hidden_states)

        # 7. LM head
        logits = self.lm_head(hidden_states)

        return logits, new_past_key_values

    def _make_causal_mask(
        self, query_length: int, key_length: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """生成因果注意力mask

        Args:
            query_length: 当前查询的长度（新token数量）
            key_length: key的总长度（包括past）

        Returns:
            mask: [1, 1, query_length, key_length]
        """
        # 创建causal mask
        mask = torch.zeros((query_length, key_length), device=device, dtype=dtype)

        if query_length > 1:
            # Prefill阶段：需要标准的causal mask
            mask = torch.triu(
                torch.full((query_length, query_length), float("-inf"), device=device, dtype=dtype),
                diagonal=1,
            )
            # 如果有past，需要在左边添加全0（可以看到所有past）
            if key_length > query_length:
                past_mask = torch.zeros(
                    (query_length, key_length - query_length), device=device, dtype=dtype
                )
                mask = torch.cat([past_mask, mask], dim=-1)
        # else: Decode阶段（query_length=1）, mask已经全为0，可以看到所有之前的token

        # 扩展为4D: [1, 1, query_length, key_length]
        return mask.unsqueeze(0).unsqueeze(0)

    def _layer_forward(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        causal_mask: torch.Tensor,
        attention_mask: torch.Tensor | None,
        layer_past: tuple | None,
        use_cache: bool,
    ) -> tuple[torch.Tensor, tuple | None]:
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

    def load_weights(
        self, weights_iterator: Generator[tuple[str, torch.Tensor], None, None]
    ) -> set[str]:
        """加载权重"""
        loaded_params = set()

        for hf_name, tensor in weights_iterator:
            # 处理权重名称映射
            our_name = self._map_weight_name(hf_name)

            if our_name is None:
                # 跳过不需要的权重（如vision模块）
                continue

            # 获取对应的参数
            try:
                param = self._get_parameter_by_name(our_name)
            except (AttributeError, KeyError):
                logger.warning(f"Parameter not found: {our_name} (from {hf_name})")
                continue

            # 检查形状
            if param.shape != tensor.shape:
                logger.warning(
                    f"Shape mismatch for {our_name}: "
                    f"expected {param.shape}, got {tensor.shape}, skipping"
                )
                continue

            # 复制权重
            param.data.copy_(tensor)
            loaded_params.add(our_name)

        return loaded_params

    def _map_weight_name(self, hf_name: str) -> str | None:
        """HuggingFace权重名 → 我们的参数名"""
        # 跳过视觉模块
        if "vision" in hf_name or "visual" in hf_name:
            return None

        # 去掉多模态模型的前缀
        # model.language_model.* -> *
        if hf_name.startswith("model.language_model."):
            hf_name = hf_name[21:]  # 去掉 "model.language_model."
        # 或者 model.* -> *
        elif hf_name.startswith("model."):
            hf_name = hf_name[6:]  # 去掉 "model."

        # 大部分名称可以直接映射
        # embed_tokens.weight -> embed_tokens.weight
        # layers.0.linear_attn.* -> layers.0.linear_attn.*
        # layers.3.self_attn.* -> layers.3.self_attn.*
        # norm.weight -> norm.weight
        # lm_head.weight -> lm_head.weight

        return hf_name

    def _get_parameter_by_name(self, name: str) -> nn.Parameter:
        """根据名称获取参数"""
        parts = name.split(".")

        obj = self
        for part in parts:
            obj = obj[int(part)] if part.isdigit() else getattr(obj, part)

        return obj  # type: ignore[return-value]
