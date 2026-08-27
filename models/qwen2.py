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

@register_model("Qwen2ForCausalLM")
class Qwen2ForCausalLM(BaseModel):
    """Qwen2 模型实现

    架构类似 Llama，使用：
    - RoPE 位置编码
    - RMSNorm
    - SwiGLU 激活函数
    - Grouped-Query Attention (GQA)
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # Embedding
        self.model_embed_tokens = nn.Embedding(
            config.vocab_size,
            config.hidden_size
        )

        # Transformer layers
        self.model_layers = nn.ModuleList([
            self._build_layer(config)
            for _ in range(config.num_hidden_layers)
        ])

        # Final norm (Qwen2 的 LayerNorm 没有 bias)
        self.model_norm = nn.LayerNorm(config.hidden_size, eps=config.rms_norm_eps, bias=False)

        # LM head
        self.lm_head = nn.Linear(
            config.hidden_size,
            config.vocab_size,
            bias=False
        )

    def _build_layer(self, config: ModelConfig) -> nn.Module:
        """构建单个 Transformer 层"""
        layer = nn.Module()

        # Qwen2 使用分离的 Q, K, V projection
        hidden_size = config.hidden_size
        num_heads = config.num_attention_heads
        num_kv_heads = getattr(config, 'num_key_value_heads', num_heads)
        head_dim = hidden_size // num_heads

        # Attention
        layer.self_attn_q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=True)
        layer.self_attn_k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=True)
        layer.self_attn_v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=True)
        layer.self_attn_o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)

        # MLP (SwiGLU)
        intermediate_size = config.intermediate_size
        layer.mlp_gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        layer.mlp_up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        layer.mlp_down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

        # Layer norms (Qwen2 的 LayerNorm 没有 bias)
        layer.input_layernorm = nn.LayerNorm(hidden_size, eps=config.rms_norm_eps, bias=False)
        layer.post_attention_layernorm = nn.LayerNorm(hidden_size, eps=config.rms_norm_eps, bias=False)

        return layer

    def load_weights(
        self,
        weights_iterator: Generator[Tuple[str, torch.Tensor], None, None]
    ) -> Set[str]:
        """加载权重"""
        loaded_params = set()
        embed_tokens_weight = None

        for hf_name, tensor in weights_iterator:
            # 保存 embed_tokens 权重用于可能的权重共享
            if hf_name == "model.embed_tokens.weight":
                embed_tokens_weight = tensor

            # 处理权重名称映射
            our_name = self._map_weight_name(hf_name)

            if our_name is None:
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

        # 处理权重共享：如果 lm_head 没有加载且 tie_word_embeddings=True
        if "lm_head.weight" not in loaded_params and embed_tokens_weight is not None:
            tie_embeddings = getattr(self.config, 'tie_word_embeddings', False)
            if tie_embeddings:
                logger.info("Tying lm_head.weight with model_embed_tokens.weight")
                self.lm_head.weight = self.model_embed_tokens.weight
                loaded_params.add("lm_head.weight")

        return loaded_params

    def _map_weight_name(self, hf_name: str) -> str:
        """HuggingFace 权重名 → 我们的参数名"""
        # Qwen2 使用 "model." 前缀
        # model.embed_tokens.weight -> model_embed_tokens.weight
        # model.layers.0.self_attn.q_proj.weight -> model_layers.0.self_attn_q_proj.weight

        name = hf_name
        name = name.replace("model.embed_tokens", "model_embed_tokens")
        name = name.replace("model.layers", "model_layers")
        name = name.replace("model.norm", "model_norm")
        name = name.replace(".self_attn.", ".self_attn_")
        name = name.replace(".mlp.", ".mlp_")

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
        hidden_states = self.model_embed_tokens(input_ids)

        # 2. 生成 position_ids (如果未提供)
        if position_ids is None:
            position_ids = torch.arange(seq_length, dtype=torch.long, device=device)
            position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)

        # 3. 生成 causal mask
        causal_mask = self._make_causal_mask(seq_length, device)

        # 4. 处理 attention_mask (如果提供)
        if attention_mask is not None:
            attention_mask = attention_mask[:, None, None, :]
            attention_mask = (1.0 - attention_mask) * torch.finfo(hidden_states.dtype).min
            causal_mask = causal_mask + attention_mask

        # 5. 通过所有层
        for layer in self.model_layers:
            hidden_states = self._layer_forward(layer, hidden_states, causal_mask, position_ids)

        # 6. 最后的 LayerNorm
        hidden_states = self.model_norm(hidden_states)

        # 7. LM head
        logits = self.lm_head(hidden_states)

        return logits

    def _make_causal_mask(self, seq_length: int, device: torch.device) -> torch.Tensor:
        """生成因果注意力 mask"""
        mask = torch.triu(
            torch.full((seq_length, seq_length), float('-inf'), device=device),
            diagonal=1
        )
        return mask.unsqueeze(0).unsqueeze(0)

    def _layer_forward(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor
    ) -> torch.Tensor:
        """单个 Transformer 层的前向传播"""
        # Attention 部分
        residual = hidden_states
        hidden_states = layer.input_layernorm(hidden_states)
        hidden_states = self._attention_forward(layer, hidden_states, attention_mask, position_ids)
        hidden_states = hidden_states + residual

        # MLP 部分
        residual = hidden_states
        hidden_states = layer.post_attention_layernorm(hidden_states)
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
        """Qwen2 的 Attention 前向传播（支持 GQA）"""
        batch_size, seq_length, hidden_size = hidden_states.shape
        num_heads = self.config.num_attention_heads
        num_kv_heads = getattr(self.config, 'num_key_value_heads', num_heads)
        head_dim = hidden_size // num_heads

        # 1. 获取 Q, K, V
        q = layer.self_attn_q_proj(hidden_states)
        k = layer.self_attn_k_proj(hidden_states)
        v = layer.self_attn_v_proj(hidden_states)

        # 2. Reshape 为 multi-head 格式
        q = q.view(batch_size, seq_length, num_heads, head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_length, num_kv_heads, head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_length, num_kv_heads, head_dim).transpose(1, 2)

        # 3. 应用 RoPE
        q, k = self._apply_rotary_pos_emb(q, k, position_ids)

        # 4. GQA: 如果 num_kv_heads < num_heads，需要重复 K, V
        if num_kv_heads != num_heads:
            num_repeats = num_heads // num_kv_heads
            k = k.repeat_interleave(num_repeats, dim=1)
            v = v.repeat_interleave(num_repeats, dim=1)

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

        # 10. 通过 o_proj
        output = layer.self_attn_o_proj(output)

        return output

    def _apply_rotary_pos_emb(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        position_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """应用 RoPE 位置编码"""
        batch_size, num_heads, seq_length, head_dim = q.shape
        device = q.device
        dtype = q.dtype

        # 获取 RoPE 参数
        rope_theta = getattr(self.config, 'rope_theta', 10000.0)

        # 1. 计算频率
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))

        # 2. 生成 position encodings
        freqs = torch.einsum('bi,j->bij', position_ids.float(), inv_freq)

        # 3. 生成 cos 和 sin
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos().to(dtype)
        sin = emb.sin().to(dtype)

        # 扩展维度以匹配 q, k
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)

        # 4. 应用旋转
        q_embed = (q * cos) + (self._rotate_half(q) * sin)
        k_embed = (k * cos) + (self._rotate_half(k) * sin)

        return q_embed, k_embed

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        """旋转张量的一半维度"""
        x1, x2 = x[..., :x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
        return torch.cat([-x2, x1], dim=-1)

    def _mlp_forward(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor
    ) -> torch.Tensor:
        """
        Qwen2 的 MLP 前向传播（SwiGLU）

        gate = gate_proj(x)
        up = up_proj(x)
        output = down_proj(silu(gate) * up)
        """
        gate = layer.mlp_gate_proj(hidden_states)
        up = layer.mlp_up_proj(hidden_states)
        output = layer.mlp_down_proj(F.silu(gate) * up)
        return output
