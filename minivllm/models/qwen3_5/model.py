from collections.abc import Generator

import torch
import torch.nn as nn

from minivllm.config import Qwen3_5Config
from minivllm.layers.attention_utils import make_causal_mask
from minivllm.layers.rms_norm import Qwen3_5RMSNorm
from minivllm.layers.rotary_embedding import Qwen3_5TextRotaryEmbedding
from minivllm.models.base_model import BaseModel, PastKeyValues
from minivllm.models.qwen3_5.decoder import Qwen3_5DecoderLayer
from minivllm.utils import get_parameter, init_logger

logger = init_logger(__name__)


class Qwen3_5Model(nn.Module):
    """
    Qwen3.5 基础模型（不含 LM Head）
    """

    def __init__(self, config: Qwen3_5Config):
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size
        self.hidden_size = config.hidden_size
        self.num_hidden_layers = config.num_hidden_layers

        # Embedding
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)

        # Decoder layers
        self.layers = nn.ModuleList(
            [
                Qwen3_5DecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        # Final layer norm
        self.norm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # RoPE（用于 full attention 层）
        self.rotary_emb = Qwen3_5TextRotaryEmbedding(
            dim=config.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_theta,
            partial_rotary_factor=config.partial_rotary_factor,
        )

        # 第一个 full_attention 层的下标（只有它的 cache 是 [batch, heads, seq, dim]，
        # 可用于推导 decode 阶段的 past 长度）
        self.first_full_attention_idx = next(
            (i for i, t in enumerate(config.layer_types) if t == "full_attention"), None
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: PastKeyValues | None = None,
        use_cache: bool = True,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, PastKeyValues | None]:
        """
        Args:
            input_ids: [batch, seq_len]
            attention_mask: [batch, 1, seq_len, total_len] 注意力掩码
            past_key_values: 每层的 (conv_state, recurrent_state) 或 (key, value)
            use_cache: 是否返回更新后的 cache
            position_ids: [batch, seq_len] 位置索引（可选覆盖，默认从 cache 长度推导）

        Returns:
            (hidden_states, new_past_key_values)
        """
        batch_size, seq_len = input_ids.shape
        hidden_states = self.embed_tokens(input_ids)

        # 计算实际序列长度（含 past）：从第一个 full_attention 层的 key 推出来
        past_length = 0
        if past_key_values is not None and self.first_full_attention_idx is not None:
            layer_cache = past_key_values[self.first_full_attention_idx]
            if layer_cache is not None:
                past_length = layer_cache[0].shape[2]
        total_length = past_length + seq_len

        # RoPE 位置（仅 full_attention 层使用），decode 时从 past 偏移
        if position_ids is None:
            position_ids = torch.arange(
                past_length, total_length, dtype=torch.long, device=input_ids.device
            ).unsqueeze(0)
            position_ids = position_ids.expand(batch_size, -1)
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # 因果掩码：prefill 需要，decode（seq_len == 1）可以整段可见
        if attention_mask is None and seq_len > 1:
            attention_mask = make_causal_mask(seq_len, total_length, device=input_ids.device)

        # 通过所有层（use_cache 只控制是否收集 cache，层内始终计算新的 cache）
        new_past_key_values: PastKeyValues = []
        for layer_idx, decoder_layer in enumerate(self.layers):
            layer_kv_cache = past_key_values[layer_idx] if past_key_values is not None else None

            hidden_states, new_kv_cache = decoder_layer(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_value=layer_kv_cache,
            )

            if use_cache:
                if new_kv_cache is None:
                    raise RuntimeError(
                        f"Layer {layer_idx} returned no KV cache with use_cache=True"
                    )
                new_past_key_values.append(new_kv_cache)

        return self.norm(hidden_states), new_past_key_values if use_cache else None


class Qwen3_5ForCausalLM(BaseModel):
    """
    Qwen3.5 用于因果语言建模的完整模型

    注意：GDN 线性注意力层持有 recurrent state，无法分页，
    因此 supports_paged_attention = False
    """

    supports_paged_attention = False

    def __init__(self, config: Qwen3_5Config):
        super().__init__()
        self.config = config

        # 基础模型
        self.model = Qwen3_5Model(config)

        # LM Head
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # 是否共享权重
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

        # 构建权重映射（用于 DefaultModelLoader）
        self._build_weight_mapping()

    def _build_weight_mapping(self) -> None:
        """构建 HuggingFace 到 Mini-vLLM 的权重映射"""
        from .loader import create_layer_mapping, create_weight_mapping

        self._weight_mapping = create_weight_mapping()

        # 为每一层生成映射
        for layer_idx in range(self.config.num_hidden_layers):
            layer_type = self.config.layer_types[layer_idx]
            layer_mapping = create_layer_mapping(layer_idx, layer_type)
            self._weight_mapping.update(layer_mapping)

    def _map_weight_name(self, hf_name: str) -> str | None:
        """
        HuggingFace 权重名 → Mini-vLLM 参数名

        Args:
            hf_name: HuggingFace 权重名称

        Returns:
            Mini-vLLM 参数名，如果不需要该权重则返回 None
        """
        # 使用预构建的映射
        return self._weight_mapping.get(hf_name, None)

    def load_weights(
        self, weights_iterator: Generator[tuple[str, torch.Tensor], None, None]
    ) -> set[str]:
        """
        加载权重（兼容 DefaultModelLoader 接口）

        Args:
            weights_iterator: 权重迭代器 (hf_name, tensor)

        Returns:
            已加载的参数名集合
        """
        loaded_params = set()

        for hf_name, tensor in weights_iterator:
            # 映射权重名称
            our_name = self._map_weight_name(hf_name)

            if our_name is None:
                # 跳过不需要的权重（如 visual, mtp 等）
                continue

            # 获取对应的参数
            try:
                param = get_parameter(self, our_name)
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

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: PastKeyValues | None = None,
        use_cache: bool = True,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, PastKeyValues | None]:
        """
        Args:
            input_ids: [batch, seq_len]
            attention_mask: [batch, 1, seq_len, total_len] 注意力掩码
            past_key_values: 每层的 KV cache 列表
            use_cache: 是否返回 KV cache
            position_ids: [batch, seq_len] 位置索引（可选覆盖）

        Returns:
            (logits, new_past_key_values):
                logits: [batch, seq_len, vocab_size]
                new_past_key_values: 更新后的 KV cache 列表（use_cache=False 时为 None）
        """
        hidden_states, new_past_key_values = self.model(
            input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            position_ids=position_ids,
        )

        # 计算 logits
        logits = self.lm_head(hidden_states)

        return logits, new_past_key_values
