from collections.abc import Generator
from typing import Any

import torch
import torch.nn as nn

from minillm.config.qwen3_5_config import Qwen3_5Config
from minillm.layers.attention_utils import make_causal_mask
from minillm.layers.rms_norm import Qwen3_5RMSNorm
from minillm.layers.rotary_embedding import Qwen3_5TextRotaryEmbedding
from minillm.models.base_model import BaseModel, PastKeyValues
from minillm.models.qwen3_5.decoder import Qwen3_5DecoderLayer
from minillm.utils.logger import init_logger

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
        block_tables: torch.Tensor | None = None,
        context_lens: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, PastKeyValues | None]:
        """
        Args:
            input_ids: [batch, seq_len] 或 [num_tokens] (paged attention)
            attention_mask: [batch, 1, seq_len, total_len] 注意力掩码
            past_key_values: 每层的 KV cache 列表 (传统方式或 paged attention)，
                use_cache 的默认值与 Qwen1 不同（这里默认 True，generate() 依赖它）
            use_cache: 是否返回 KV cache
            block_tables: [batch_size, max_num_blocks] (paged attention)
            context_lens: [batch_size] (paged attention)
            cu_seqlens: [batch_size + 1] (paged attention)
            position_ids: [batch, seq_len] 位置索引（可选覆盖，默认从 cache 长度推导）

        Returns:
            (hidden_states, new_past_key_values):
                hidden_states: [batch, seq_len, hidden_size] 或 [num_tokens, hidden_size]
                new_past_key_values: 更新后的 KV cache 列表
        """
        # 检测输入形状
        if input_ids.dim() == 1:
            # Paged attention: [num_tokens]
            num_tokens = input_ids.shape[0]
            hidden_states = self.embed_tokens(input_ids)  # [num_tokens, hidden_size]

            # 生成位置编码
            if position_ids is None:
                position_ids = torch.arange(num_tokens, device=input_ids.device)

            position_embeddings = self.rotary_emb(hidden_states, position_ids)
            attention_mask = None  # Paged attention 不使用 attention_mask
        else:
            # 传统方式: [batch, seq_len]
            batch_size, seq_len = input_ids.shape

            # Embedding
            hidden_states = self.embed_tokens(input_ids)

            # 计算实际的序列长度（包括 past），从第一个 full_attention 层的 cache 推导
            past_length = 0
            if past_key_values is not None and self.first_full_attention_idx is not None:
                layer_cache = past_key_values[self.first_full_attention_idx]
                if layer_cache is not None:
                    past_length = layer_cache[0].shape[2]

            total_length = past_length + seq_len

            # 生成位置编码（用于 full attention 层），decode 时从 past 偏移
            if position_ids is None:
                position_ids = torch.arange(
                    past_length, total_length, dtype=torch.long, device=input_ids.device
                ).unsqueeze(0)
                position_ids = position_ids.expand(batch_size, -1)

            position_embeddings = self.rotary_emb(hidden_states, position_ids)

            # 创建因果掩码（如果未提供），对 past 部分左侧放开注意力
            if attention_mask is None and seq_len > 1:
                attention_mask = make_causal_mask(seq_len, total_length, device=input_ids.device)

        # 通过所有层（use_cache 只控制是否收集 cache，层内始终计算新的 cache）
        new_past_key_values: PastKeyValues = []
        for layer_idx, decoder_layer in enumerate(self.layers):
            # 获取该层的 KV cache
            layer_kv_cache = past_key_values[layer_idx] if past_key_values is not None else None

            # 前向传播
            hidden_states, new_kv_cache = decoder_layer(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_value=layer_kv_cache,
                block_tables=block_tables,
                context_lens=context_lens,
                cu_seqlens=cu_seqlens,
            )

            if use_cache:
                if new_kv_cache is None:
                    raise RuntimeError(
                        f"Layer {layer_idx} returned no KV cache with use_cache=True"
                    )
                new_past_key_values.append(new_kv_cache)

        # 最终 LayerNorm
        hidden_states = self.norm(hidden_states)

        return hidden_states, new_past_key_values if use_cache else None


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
        """构建 HuggingFace 到 miniLLM 的权重映射"""
        from .loader import create_layer_mapping, create_weight_mapping

        self._weight_mapping = create_weight_mapping()

        # 为每一层生成映射
        for layer_idx in range(self.config.num_hidden_layers):
            layer_type = self.config.layer_types[layer_idx]
            layer_mapping = create_layer_mapping(layer_idx, layer_type)
            self._weight_mapping.update(layer_mapping)

    def _map_weight_name(self, hf_name: str) -> str | None:
        """
        HuggingFace 权重名 → miniLLM 参数名

        Args:
            hf_name: HuggingFace 权重名称

        Returns:
            miniLLM 参数名，如果不需要该权重则返回 None
        """
        # 使用预构建的映射
        return self._weight_mapping.get(hf_name, None)

    def _get_parameter_by_name(self, name: str) -> nn.Parameter:
        """根据名称获取参数"""
        parts = name.split(".")
        obj: Any = self
        for part in parts:
            obj = obj[int(part)] if part.isdigit() else getattr(obj, part)
        return obj  # type: ignore[return-value]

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

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: PastKeyValues | None = None,
        use_cache: bool = True,
        block_tables: torch.Tensor | None = None,
        context_lens: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, PastKeyValues | None]:
        """
        Args:
            input_ids: [batch, seq_len] 或 [num_tokens] (paged attention)
            attention_mask: [batch, 1, seq_len, total_len] 注意力掩码
            past_key_values: 每层的 KV cache 列表（use_cache 默认 True，与 Qwen1 不同）
            use_cache: 是否返回 KV cache
            block_tables: [batch_size, max_num_blocks] (paged attention)
            context_lens: [batch_size] (paged attention)
            cu_seqlens: [batch_size + 1] (paged attention)
            position_ids: [batch, seq_len] 位置索引（可选覆盖）

        Returns:
            (logits, new_past_key_values):
                logits: [batch, seq_len, vocab_size] 或 [num_tokens, vocab_size]
                new_past_key_values: 更新后的 KV cache 列表（如果 use_cache=False 则为 None）
        """
        # 通过基础模型
        hidden_states, new_past_key_values = self.model(
            input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            block_tables=block_tables,
            context_lens=context_lens,
            cu_seqlens=cu_seqlens,
            position_ids=position_ids,
        )

        # 计算 logits
        logits = self.lm_head(hidden_states)

        return logits, new_past_key_values

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 50,
        temperature: float = 1.0,
        top_k: int | None = None,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        """
        简单的贪婪生成

        Args:
            input_ids: [batch, seq_len] 输入 token IDs
            max_new_tokens: 最大生成 token 数
            temperature: 温度参数（0 表示贪婪采样）
            top_k: Top-K 采样
            eos_token_id: EOS token ID，遇到时停止生成

        Returns:
            generated_ids: [batch, seq_len + max_new_tokens]
        """
        generated_ids = input_ids
        use_sampling = temperature > 0

        # Prefill 阶段
        logits, past_key_values = self(input_ids)
        next_token_logits = logits[:, -1, :]

        # 采样下一个 token
        if use_sampling:
            next_token_logits = next_token_logits / temperature

            if top_k is not None:
                top_k_logits, top_k_indices = torch.topk(next_token_logits, top_k)
                next_token_logits = torch.full_like(next_token_logits, float("-inf"))
                next_token_logits.scatter_(1, top_k_indices, top_k_logits)

            probs = torch.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
        else:
            # 贪婪采样
            if top_k is not None:
                top_k_logits, top_k_indices = torch.topk(next_token_logits, top_k)
                next_token = top_k_indices[:, :1]
            else:
                next_token = next_token_logits.argmax(dim=-1, keepdim=True)

        generated_ids = torch.cat([generated_ids, next_token], dim=1)

        # 检查是否遇到 EOS token
        if eos_token_id is not None and next_token.item() == eos_token_id:
            return generated_ids

        # Decode 阶段（逐个生成）
        for _ in range(max_new_tokens - 1):
            logits, past_key_values = self(
                next_token,
                past_key_values=past_key_values,
            )

            next_token_logits = logits[:, -1, :]

            if use_sampling:
                next_token_logits = next_token_logits / temperature

                if top_k is not None:
                    top_k_logits, top_k_indices = torch.topk(next_token_logits, top_k)
                    next_token_logits = torch.full_like(next_token_logits, float("-inf"))
                    next_token_logits.scatter_(1, top_k_indices, top_k_logits)

                probs = torch.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                # 贪婪采样
                if top_k is not None:
                    top_k_logits, top_k_indices = torch.topk(next_token_logits, top_k)
                    next_token = top_k_indices[:, :1]
                else:
                    next_token = next_token_logits.argmax(dim=-1, keepdim=True)

            generated_ids = torch.cat([generated_ids, next_token], dim=1)

            # 检查是否遇到 EOS token
            if eos_token_id is not None and next_token.item() == eos_token_id:
                break

        return generated_ids
