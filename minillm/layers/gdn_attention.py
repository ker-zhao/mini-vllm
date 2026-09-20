import torch
import torch.nn as nn
import torch.nn.functional as F

from minillm.config.qwen3_5_config import Qwen3_5Config


def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    """
    L2 归一化

    Args:
        x: 输入张量
        dim: 归一化的维度
        eps: 防止除零的小值

    Returns:
        归一化后的张量
    """
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


class Qwen3_5RMSNormGated(nn.Module):
    """
    带门控的 RMSNorm

    在归一化后应用门控机制
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        self.activation = "silu"

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden_states: [..., hidden_size]
            gate: 门控信号，形状同 hidden_states

        Returns:
            归一化并门控后的输出
        """
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)

        # RMS 归一化
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)

        # 应用权重
        hidden_states = self.weight * hidden_states.to(input_dtype)

        # 应用门控（使用 SiLU 激活）
        hidden_states = hidden_states * F.silu(gate.to(torch.float32))

        return hidden_states.to(input_dtype)


def torch_chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """
    Gated Delta Rule 的分块实现（Pure PyTorch 版本）

    这是 Qwen3.5 GatedDeltaNet 的核心算法，实现高效的线性注意力机制。

    Args:
        query: [batch, num_heads, seq_len, head_dim]
        key: [batch, num_heads, seq_len, head_dim]
        value: [batch, num_heads, seq_len, head_dim]
        g: 门控衰减 [batch, num_heads, seq_len]
        beta: 学习率 [batch, num_heads, seq_len]
        chunk_size: 分块大小
        initial_state: 初始递归状态 [batch, num_heads, k_dim, v_dim]
        output_final_state: 是否输出最终状态
        use_qk_l2norm_in_kernel: 是否对 q 和 k 使用 L2 归一化

    Returns:
        (output, final_state):
            output: [batch, seq_len, num_heads, head_dim]
            final_state: 最终递归状态或 None
    """
    initial_dtype = query.dtype

    # 可选的 L2 归一化
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)

    # 转置为 [batch, num_heads, seq_len, dim] 并转换为 float32
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]

    # 填充到 chunk_size 的倍数
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    if pad_size > 0:
        query = F.pad(query, (0, 0, 0, pad_size))
        key = F.pad(key, (0, 0, 0, pad_size))
        value = F.pad(value, (0, 0, 0, pad_size))
        beta = F.pad(beta, (0, pad_size))
        g = F.pad(g, (0, pad_size))

    total_sequence_length = sequence_length + pad_size

    # 缩放 query
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    # 计算 beta 加权的 value 和 key
    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)

    # 重塑为分块形式
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
        for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)

    # 上三角掩码
    mask = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0
    )

    # 计算分块内的衰减
    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()

    # 计算块内注意力矩阵
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)

    # 迭代更新注意力矩阵
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)

    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)

    # 计算加权后的 value
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))

    # 初始化递归状态（output_final_state=False 时会在函数末尾置回 None）
    last_recurrent_state: torch.Tensor | None
    if initial_state is None:
        last_recurrent_state = torch.zeros(
            batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device
        )
    else:
        last_recurrent_state = initial_state.to(value)

    core_attn_out = torch.zeros_like(value)
    mask = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1
    )

    # 处理每个分块
    num_chunks = total_sequence_length // chunk_size
    for i in range(num_chunks):
        q_i = query[:, :, i]
        k_i = key[:, :, i]
        v_i = value[:, :, i]

        # 块内注意力
        attn = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]

        # 使用递归状态
        v_prime = k_cumdecay[:, :, i] @ last_recurrent_state
        v_new = v_i - v_prime

        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state

        core_attn_out[:, :, i] = attn_inter + attn @ v_new

        # 更新递归状态
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None

    # 重塑输出并去除填充
    core_attn_out = core_attn_out.reshape(
        core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1]
    )
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)

    return core_attn_out, last_recurrent_state


class Qwen3_5GatedDeltaNet(nn.Module):
    """
    Qwen3.5 的 Gated Delta Network（线性注意力）

    这是 Qwen3.5 的创新组件，使用线性复杂度的注意力机制。
    """

    def __init__(self, config: Qwen3_5Config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads

        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.layer_idx = layer_idx
        self.activation = config.hidden_act
        self.layer_norm_epsilon = config.rms_norm_eps

        # Conv1D 用于处理 QKV
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
        )

        # 时间步投影参数
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))

        # A 参数（衰减因子）
        A = torch.empty(self.num_v_heads).uniform_(0.01, 16)
        self.A_log = nn.Parameter(torch.log(A))

        # 门控 RMSNorm
        self.norm = Qwen3_5RMSNormGated(self.head_v_dim, eps=self.layer_norm_epsilon)

        # 输出投影
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

        # 输入投影
        self.in_proj_qkv = nn.Linear(
            self.hidden_size, self.key_dim * 2 + self.value_dim, bias=False
        )
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)  # 门控信号
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)  # beta
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)  # alpha

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_value: tuple[torch.Tensor | None, torch.Tensor | None] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            hidden_states: [batch, seq_len, hidden_size]
            attention_mask: 暂时忽略（TODO: 支持 padding mask）
            past_key_value: (conv_state, recurrent_state)
                - conv_state: 因果卷积状态 [batch, conv_dim, kernel_size - 1]
                - recurrent_state: 递归状态 [batch, num_heads, k_dim, v_dim]

        Returns:
            (output, new_past_key_value):
                output: [batch, seq_len, hidden_size]
                new_past_key_value: (new_conv_state, last_recurrent_state)
        """
        batch_size, seq_len, _ = hidden_states.shape

        # 投影得到 QKV
        mixed_qkv = self.in_proj_qkv(hidden_states)  # [batch, seq_len, key_dim*2 + value_dim]

        # 转置用于卷积 [batch, channels, seq_len]
        mixed_qkv = mixed_qkv.transpose(1, 2)

        # 应用因果卷积：拼接上一步的卷积状态，避免 decode 时丢失历史
        # （等价于 padding=kernel_size-1 的因果卷积，但历史来自缓存的 conv_state）
        pad = self.conv_kernel_size - 1
        conv_state, recurrent_state = past_key_value if past_key_value is not None else (None, None)
        if conv_state is None:
            conv_state = mixed_qkv.new_zeros(batch_size, self.conv_dim, pad)
        conv_input = torch.cat([conv_state, mixed_qkv], dim=-1)  # [batch, conv_dim, pad + seq_len]
        mixed_qkv = F.conv1d(conv_input, self.conv1d.weight, self.conv1d.bias, groups=self.conv_dim)
        new_conv_state = conv_input[..., -pad:] if pad > 0 else conv_input[..., :0]
        new_conv_state = new_conv_state.contiguous()

        # 应用激活函数
        if self.activation == "silu":
            mixed_qkv = F.silu(mixed_qkv)
        elif self.activation == "gelu":
            mixed_qkv = F.gelu(mixed_qkv)

        # 转置回来 [batch, seq_len, channels]
        mixed_qkv = mixed_qkv.transpose(1, 2)

        # 分离 Q, K, V
        query, key, value = torch.split(
            mixed_qkv,
            [self.key_dim, self.key_dim, self.value_dim],
            dim=-1,
        )

        # 重塑为多头形式
        query = query.reshape(batch_size, seq_len, self.num_k_heads, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, self.num_k_heads, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, self.num_v_heads, self.head_v_dim)

        # 计算门控信号 z
        z = self.in_proj_z(hidden_states)
        z = z.reshape(batch_size, seq_len, self.num_v_heads, self.head_v_dim)

        # 计算 beta 和 g
        b = self.in_proj_b(hidden_states)  # [batch, seq_len, num_v_heads]
        a = self.in_proj_a(hidden_states)  # [batch, seq_len, num_v_heads]

        beta = torch.sigmoid(b)
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)

        # 如果 value heads 多于 key heads，需要重复 query 和 key
        if self.num_v_heads > self.num_k_heads:
            repeat_factor = self.num_v_heads // self.num_k_heads
            query = query.repeat_interleave(repeat_factor, dim=2)
            key = key.repeat_interleave(repeat_factor, dim=2)

        # 应用 Gated Delta Rule
        core_attn_out, last_recurrent_state = torch_chunk_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=recurrent_state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )

        # 重塑为 2D 用于归一化
        core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)

        # 应用门控 RMSNorm
        core_attn_out = self.norm(core_attn_out, z)

        # 重塑回 3D
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)

        # 输出投影
        output = self.out_proj(core_attn_out)

        # output_final_state=True，因此最终状态一定存在
        if last_recurrent_state is None:
            raise RuntimeError("Gated Delta Rule did not return a final recurrent state")
        return output, (new_conv_state, last_recurrent_state)
