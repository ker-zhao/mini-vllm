import math
from collections.abc import Generator

import torch
import torch.nn as nn
import torch.nn.functional

from ..config.model_config import ModelConfig
from ..utils.logger import init_logger
from . import register_model
from .base_model import BaseModel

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
        self.wte = nn.Embedding(config.vocab_size, config.hidden_size)

        # Transformer层
        self.h = nn.ModuleList([self._build_layer(config) for _ in range(config.num_hidden_layers)])

        self.ln_f = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # Qwen的lm_head
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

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

        # RMSNorm (注意：Qwen的RMSNorm没有bias)
        layer.ln_1 = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        layer.ln_2 = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        return layer

    def load_weights(
        self, weights_iterator: Generator[tuple[str, torch.Tensor], None, None]
    ) -> set[str]:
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
        return name.replace("mlp.c_proj", "mlp_c_proj")

    def _get_parameter_by_name(self, name: str) -> nn.Parameter:
        """根据名称获取参数"""
        parts = name.split(".")

        obj = self
        for part in parts:
            obj = obj[int(part)] if part.isdigit() else getattr(obj, part)

        return obj  # type: ignore[return-value]

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]] | None]:
        """
        完整的前向传播

        Args:
            input_ids: [batch_size, seq_length]
            attention_mask: [batch_size, seq_length] 可选
            past_key_values: KV Cache，每层的 (key, value) tuple
            use_cache: 是否返回 KV Cache

        Returns:
            logits: [batch_size, seq_length, vocab_size]
            new_past_key_values: 更新后的 KV Cache (如果 use_cache=True)
        """
        batch_size, seq_length = input_ids.shape
        device = input_ids.device

        # 1. Embedding
        hidden_states = self.wte(input_ids)

        # 2. 计算实际的序列长度（包括 past）
        past_length = 0
        if past_key_values is not None and len(past_key_values) > 0:
            past_length = past_key_values[0][0].shape[2]  # key shape: [batch, heads, seq, dim]

        total_length = past_length + seq_length

        # 3. 生成 causal mask
        causal_mask = self._make_causal_mask(seq_length, total_length, device)

        # 4. 处理 attention_mask (如果提供)
        if attention_mask is not None:
            # 转换为 4D: [batch, 1, 1, seq]
            attention_mask = attention_mask[:, None, None, :]
            attention_mask = (1.0 - attention_mask) * torch.finfo(hidden_states.dtype).min
            # 合并到 causal_mask
            causal_mask = causal_mask + attention_mask

        # 5. 通过所有层
        new_past_key_values = [] if use_cache else None
        for layer_idx, layer in enumerate(self.h):
            layer_past = past_key_values[layer_idx] if past_key_values is not None else None
            hidden_states, new_layer_past = self._layer_forward(
                layer, hidden_states, causal_mask, layer_past, use_cache
            )
            if use_cache:
                new_past_key_values.append(new_layer_past)

        # 6. 最后的 LayerNorm
        hidden_states = self.ln_f(hidden_states)

        # 7. LM head
        logits = self.lm_head(hidden_states)

        return logits, new_past_key_values

    def _make_causal_mask(
        self, query_length: int, key_length: int, device: torch.device
    ) -> torch.Tensor:
        """
        生成因果注意力mask

        Args:
            query_length: 当前查询的长度（新 token 数量）
            key_length: key 的总长度（包括 past）

        Returns:
            mask: [1, 1, query_length, key_length]
                  当前 token 只能看到它之前的 token
        """
        # 创建 causal mask
        # query 的位置从 key_length - query_length 开始
        mask = torch.zeros((query_length, key_length), device=device, dtype=torch.float32)

        if query_length > 1:
            # Prefill 阶段：需要标准的 causal mask
            # 例如 query_length=4, key_length=4:
            # [[0, -inf, -inf, -inf],
            #  [0,    0, -inf, -inf],
            #  [0,    0,    0, -inf],
            #  [0,    0,    0,    0]]
            mask = torch.triu(
                torch.full((query_length, query_length), float("-inf"), device=device),
                diagonal=1,
            )
            # 如果有 past，需要在左边添加全 0（可以看到所有 past）
            if key_length > query_length:
                past_mask = torch.zeros(
                    (query_length, key_length - query_length), device=device, dtype=torch.float32
                )
                mask = torch.cat([past_mask, mask], dim=-1)
        # else: Decode 阶段（query_length=1）, mask 已经全为 0，可以看到所有之前的 token

        # 扩展为 4D: [1, 1, query_length, key_length]
        return mask.unsqueeze(0).unsqueeze(0)

    def _layer_forward(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """
        单个 Transformer 层的前向传播

        结构:
        1. residual = hidden_states
        2. hidden_states = ln_1(hidden_states)
        3. hidden_states = attention(hidden_states) + residual
        4. residual = hidden_states
        5. hidden_states = ln_2(hidden_states)
        6. hidden_states = mlp(hidden_states) + residual

        Returns:
            hidden_states: 输出
            new_past_key_value: 更新后的 KV Cache
        """
        # Attention部分
        residual = hidden_states
        hidden_states = layer.ln_1(hidden_states)
        hidden_states, new_past_key_value = self._attention_forward(
            layer, hidden_states, attention_mask, past_key_value, use_cache
        )
        hidden_states = hidden_states + residual

        # MLP部分
        residual = hidden_states
        hidden_states = layer.ln_2(hidden_states)
        hidden_states = self._mlp_forward(layer, hidden_states)
        hidden_states = hidden_states + residual

        return hidden_states, new_past_key_value

    def _attention_forward(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """
        Qwen 的 Attention 前向传播（支持 KV Cache）

        Steps:
        1. 通过 c_attn 获取 QKV (已合并)
        2. 拆分为 Q, K, V
        3. Reshape 为 multi-head 格式
        4. 如果有 past_key_value，拼接到 K, V
        5. 应用 RoPE 到 Q, K
        6. 计算 attention scores
        7. 应用 causal mask
        8. Softmax
        9. 乘以 V
        10. 通过 c_proj 输出

        Returns:
            output: attention 输出
            new_past_key_value: (key, value) 如果 use_cache=True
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

        # 4. 应用 RoPE (在拼接 cache 之前)
        # 计算当前 token 的 position_ids
        past_length = 0
        if past_key_value is not None:
            past_length = past_key_value[0].shape[2]

        q, k = self._apply_rotary_pos_emb(q, k, past_length)

        # 5. 如果有 past_key_value，拼接
        if past_key_value is not None:
            past_k, past_v = past_key_value
            k = torch.cat([past_k, k], dim=2)  # [batch, heads, past_seq+seq, head_dim]
            v = torch.cat([past_v, v], dim=2)

        # 6. 保存新的 cache
        new_past_key_value = (k, v) if use_cache else None

        # 7. 计算 attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)

        # 8. 应用 mask
        scores = scores + attention_mask

        # 9. Softmax
        attn_weights = torch.nn.functional.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)

        # 10. 乘以 V
        output = torch.matmul(attn_weights, v)

        # 11. Reshape 回来
        output = output.transpose(1, 2).contiguous()
        output = output.view(batch_size, seq_length, hidden_size)

        # 12. 通过 c_proj
        output = layer.attn_c_proj(output)

        return output, new_past_key_value

    def _apply_rotary_pos_emb(
        self, q: torch.Tensor, k: torch.Tensor, past_length: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        应用 RoPE 位置编码

        Args:
            q: [batch, num_heads, seq_len, head_dim]
            k: [batch, num_heads, seq_len, head_dim]
            past_length: 之前已处理的序列长度

        Returns:
            q, k with RoPE applied
        """
        batch_size, num_heads, seq_length, head_dim = q.shape
        device = q.device
        dtype = q.dtype

        # 生成 position_ids: [batch, seq_len]
        # 如果有 past，position_ids 从 past_length 开始
        position_ids = torch.arange(
            past_length, past_length + seq_length, dtype=torch.long, device=device
        )
        position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)

        # 获取 RoPE 参数
        rope_theta = getattr(self.config, "rotary_emb_base", 10000.0)

        # 1. 计算频率
        # freqs: [head_dim // 2]
        inv_freq = 1.0 / (
            rope_theta
            ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
        )

        # 2. 生成 position encodings
        # position_ids: [batch, seq_len] -> [batch, seq_len, 1]
        # inv_freq: [head_dim // 2] -> [1, 1, head_dim // 2]
        # freqs: [batch, seq_len, head_dim // 2]
        freqs = torch.einsum("bi,j->bij", position_ids.float(), inv_freq)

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
        x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
        return torch.cat([-x2, x1], dim=-1)

    def _mlp_forward(self, layer: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Qwen 的 MLP 前向传播

        Qwen 使用 SwiGLU:
        gate = w1(x)
        up = w2(x)
        output = c_proj(silu(gate) * up)
        """
        gate = layer.mlp_w2(hidden_states)  # qwen 的w2才是gate_proj
        up = layer.mlp_w1(hidden_states)
        return layer.mlp_c_proj(torch.nn.functional.silu(gate) * up)
