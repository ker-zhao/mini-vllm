import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Set, Generator, Tuple, Optional

from . import register_model
from .base_model import BaseModel
from ..config.model_config import ModelConfig
from ..utils.logger import init_logger

logger = init_logger(__name__)

@register_model("QWenLMHeadModel")
class QWenLMHeadModel(BaseModel):
    """Qwen模型（Week 9简化版，结构与Llama类似）

    支持 Qwen1 (QWenLMHeadModel) 架构
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # Qwen使用wte作为embedding的名字
        self.wte = nn.Embedding(
            config.vocab_size,
            config.hidden_size
        )

        # Transformer层
        self.h = nn.ModuleList([
            self._build_layer(config)
            for _ in range(config.num_hidden_layers)
        ])

        self.ln_f = nn.LayerNorm(config.hidden_size, bias=not config.no_bias)

        # Qwen的lm_head
        self.lm_head = nn.Linear(
            config.hidden_size,
            config.vocab_size,
            bias=False
        )

    def _build_layer(self, config: ModelConfig) -> nn.Module:
        """构建单个Transformer层（简化版）"""
        layer = nn.Module()

        # Qwen的注意力层使用c_attn（合并的QKV）
        # 我们创建一个合并的Linear来接收权重
        layer.attn_c_attn = nn.Linear(config.hidden_size, config.hidden_size * 3, bias=True)
        layer.attn_c_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

        # Qwen的FFN层
        layer.mlp_w1 = nn.Linear(config.hidden_size, config.intermediate_size // 2, bias=False)
        layer.mlp_w2 = nn.Linear(config.hidden_size, config.intermediate_size // 2, bias=False)
        layer.mlp_c_proj = nn.Linear(config.intermediate_size // 2, config.hidden_size, bias=False)

        # LayerNorm (注意：Qwen的LayerNorm没有bias)
        layer.ln_1 = nn.LayerNorm(config.hidden_size, eps=config.rms_norm_eps, bias=not config.no_bias)
        layer.ln_2 = nn.LayerNorm(config.hidden_size, eps=config.rms_norm_eps, bias=not config.no_bias)

        return layer

    def load_weights(
        self,
        weights_iterator: Generator[Tuple[str, torch.Tensor], None, None]
    ) -> Set[str]:
        """加载权重"""
        loaded_params = set()

        for hf_name, tensor in weights_iterator:
            # 处理权重名称映射
            our_name = self._map_weight_name(hf_name)

            if our_name is None:
                # 跳过不需要的权重
                continue

            # 获取对应的参数
            try:
                param = self._get_parameter_by_name(our_name)
            except (AttributeError, KeyError) as e:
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

    def _map_weight_name(self, hf_name: str) -> str:
        """HuggingFace权重名 → 我们的参数名"""
        # Qwen的权重名称映射
        # transformer.wte.weight -> wte.weight
        # transformer.h.0.attn.c_attn.weight -> h.0.attn_c_attn.weight
        # transformer.ln_f.weight -> ln_f.weight

        if hf_name.startswith("transformer."):
            hf_name = hf_name[12:]  # 去掉 "transformer." 前缀

        # 直接映射，使用下划线连接
        name = hf_name
        name = name.replace("attn.c_attn", "attn_c_attn")
        name = name.replace("attn.c_proj", "attn_c_proj")
        name = name.replace("mlp.w1", "mlp_w1")
        name = name.replace("mlp.w2", "mlp_w2")
        name = name.replace("mlp.c_proj", "mlp_c_proj")

        return name

    def _get_parameter_by_name(self, name: str) -> nn.Parameter:
        """根据名称获取参数"""
        parts = name.split(".")

        obj = self
        for part in parts:
            if part.isdigit():
                obj = obj[int(part)]
            else:
                obj = getattr(obj, part)

        return obj

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        完整的前向传播

        Args:
            input_ids: [batch_size, seq_length]
            attention_mask: [batch_size, seq_length] 可选
            position_ids: [batch_size, seq_length] 可选

        Returns:
            logits: [batch_size, seq_length, vocab_size]
        """
        batch_size, seq_length = input_ids.shape
        device = input_ids.device

        # 1. Embedding
        hidden_states = self.wte(input_ids)

        # 2. 生成 position_ids (如果未提供)
        if position_ids is None:
            position_ids = torch.arange(seq_length, dtype=torch.long, device=device)
            position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)

        # 3. 生成 causal mask
        causal_mask = self._make_causal_mask(seq_length, device)

        # 4. 处理 attention_mask (如果提供)
        if attention_mask is not None:
            # 转换为 4D: [batch, 1, 1, seq]
            attention_mask = attention_mask[:, None, None, :]
            attention_mask = (1.0 - attention_mask) * torch.finfo(hidden_states.dtype).min
            # 合并到 causal_mask
            causal_mask = causal_mask + attention_mask

        # 5. 通过所有层
        for layer in self.h:
            hidden_states = self._layer_forward(layer, hidden_states, causal_mask, position_ids)

        # 6. 最后的 LayerNorm
        hidden_states = self.ln_f(hidden_states)

        # 7. LM head
        logits = self.lm_head(hidden_states)

        return logits

    def _make_causal_mask(self, seq_length: int, device: torch.device) -> torch.Tensor:
        """
        生成因果注意力mask

        Returns:
            mask: [1, 1, seq_length, seq_length]
                  上三角为 -inf，对角线及下方为 0
        """
        mask = torch.triu(
            torch.full((seq_length, seq_length), float('-inf'), device=device),
            diagonal=1
        )
        # 扩展为 4D: [1, 1, seq, seq]
        return mask.unsqueeze(0).unsqueeze(0)

    def _layer_forward(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor
    ) -> torch.Tensor:
        """
        单个 Transformer 层的前向传播

        结构:
        1. residual = hidden_states
        2. hidden_states = ln_1(hidden_states)
        3. hidden_states = attention(hidden_states) + residual
        4. residual = hidden_states
        5. hidden_states = ln_2(hidden_states)
        6. hidden_states = mlp(hidden_states) + residual
        """
        # Attention部分
        residual = hidden_states
        hidden_states = layer.ln_1(hidden_states)
        hidden_states = self._attention_forward(layer, hidden_states, attention_mask, position_ids)
        hidden_states = hidden_states + residual

        # MLP部分
        residual = hidden_states
        hidden_states = layer.ln_2(hidden_states)
        hidden_states = self._mlp_forward(layer, hidden_states)
        hidden_states = hidden_states + residual

        return hidden_states

    def _attention_forward(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor
    ) -> torch.Tensor:
        """
        Qwen 的 Attention 前向传播

        Steps:
        1. 通过 c_attn 获取 QKV (已合并)
        2. 拆分为 Q, K, V
        3. Reshape 为 multi-head 格式
        4. 应用 RoPE 到 Q, K
        5. 计算 attention scores
        6. 应用 causal mask
        7. Softmax
        8. 乘以 V
        9. 通过 c_proj 输出
        """
        batch_size, seq_length, hidden_size = hidden_states.shape
        num_heads = self.config.num_attention_heads
        head_dim = hidden_size // num_heads

        # 1. 获取 QKV (合并的)
        qkv = layer.attn_c_attn(hidden_states)  # [batch, seq, 3*hidden_size]

        # 2. 拆分为 Q, K, V
        q, k, v = qkv.split(hidden_size, dim=-1)

        # 3. Reshape 为 multi-head 格式
        q = q.view(batch_size, seq_length, num_heads, head_dim)
        k = k.view(batch_size, seq_length, num_heads, head_dim)
        v = v.view(batch_size, seq_length, num_heads, head_dim)

        # 转置为 [batch, num_heads, seq, head_dim]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # 4. 应用 RoPE
        q, k = self._apply_rotary_pos_emb(q, k, position_ids)

        # 5. 计算 attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)

        # 6. 应用 mask
        scores = scores + attention_mask

        # 7. Softmax
        attn_weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)

        # 8. 乘以 V
        output = torch.matmul(attn_weights, v)

        # 9. Reshape 回来
        output = output.transpose(1, 2).contiguous()
        output = output.view(batch_size, seq_length, hidden_size)

        # 10. 通过 c_proj
        output = layer.attn_c_proj(output)

        return output

    def _apply_rotary_pos_emb(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        position_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        应用 RoPE 位置编码

        Args:
            q: [batch, num_heads, seq_len, head_dim]
            k: [batch, num_heads, seq_len, head_dim]
            position_ids: [batch, seq_len]

        Returns:
            q, k with RoPE applied
        """
        batch_size, num_heads, seq_length, head_dim = q.shape
        device = q.device
        dtype = q.dtype

        # 获取 RoPE 参数
        rope_theta = getattr(self.config, 'rotary_emb_base', 10000.0)

        # 1. 计算频率
        # freqs: [head_dim // 2]
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))

        # 2. 生成 position encodings
        # position_ids: [batch, seq_len] -> [batch, seq_len, 1]
        # inv_freq: [head_dim // 2] -> [1, 1, head_dim // 2]
        # freqs: [batch, seq_len, head_dim // 2]
        freqs = torch.einsum('bi,j->bij', position_ids.float(), inv_freq)

        # 3. 生成 cos 和 sin
        # emb: [batch, seq_len, head_dim]
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos().to(dtype)
        sin = emb.sin().to(dtype)

        # 扩展维度以匹配 q, k
        # [batch, 1, seq_len, head_dim]
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)

        # 4. 应用旋转
        q_embed = (q * cos) + (self._rotate_half(q) * sin)
        k_embed = (k * cos) + (self._rotate_half(k) * sin)

        return q_embed, k_embed

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        """
        旋转张量的一半维度

        Args:
            x: [..., head_dim]

        Returns:
            rotated x
        """
        x1, x2 = x[..., :x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
        return torch.cat([-x2, x1], dim=-1)

    def _mlp_forward(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor
    ) -> torch.Tensor:
        """
        Qwen 的 MLP 前向传播

        Qwen 使用 SwiGLU:
        gate = w1(x)
        up = w2(x)
        output = c_proj(silu(gate) * up)
        """
        gate = layer.mlp_w1(hidden_states)
        up = layer.mlp_w2(hidden_states)
        output = layer.mlp_c_proj(F.silu(gate) * up)
        return output
