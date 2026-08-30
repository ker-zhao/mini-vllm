import torch
import torch.nn as nn

from minillm.config.qwen3_5_config import Qwen3_5Config
from minillm.layers.rms_norm import Qwen3_5RMSNorm
from minillm.layers.rotary_embedding import Qwen3_5TextRotaryEmbedding
from minillm.models.qwen3_5.decoder import Qwen3_5DecoderLayer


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

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor] | torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor] | torch.Tensor]]:
        """
        Args:
            input_ids: [batch, seq_len]
            position_ids: [batch, seq_len] 位置索引
            attention_mask: [batch, 1, seq_len, seq_len] 注意力掩码
            kv_caches: 每层的 KV cache 列表

        Returns:
            (hidden_states, new_kv_caches):
                hidden_states: [batch, seq_len, hidden_size]
                new_kv_caches: 更新后的 KV cache 列表
        """
        batch_size, seq_len = input_ids.shape

        # Embedding
        hidden_states = self.embed_tokens(input_ids)

        # 生成位置编码（用于 full attention 层）
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
            position_ids = position_ids.expand(batch_size, -1)

        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # 创建因果掩码（如果未提供）
        if attention_mask is None and seq_len > 1:
            attention_mask = torch.triu(
                torch.full((seq_len, seq_len), float("-inf"), device=input_ids.device), diagonal=1
            )
            attention_mask = attention_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, seq_len]

        # 通过所有层
        new_kv_caches = []
        for layer_idx, decoder_layer in enumerate(self.layers):
            # 获取该层的 KV cache
            layer_kv_cache = kv_caches[layer_idx] if kv_caches is not None else None

            # 前向传播
            hidden_states, new_kv_cache = decoder_layer(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                kv_cache=layer_kv_cache,
            )

            new_kv_caches.append(new_kv_cache)

        # 最终 LayerNorm
        hidden_states = self.norm(hidden_states)

        return hidden_states, new_kv_caches


class Qwen3_5ForCausalLM(nn.Module):
    """
    Qwen3.5 用于因果语言建模的完整模型
    """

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

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor] | torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor] | torch.Tensor]]:
        """
        Args:
            input_ids: [batch, seq_len]
            position_ids: [batch, seq_len] 位置索引
            attention_mask: [batch, 1, seq_len, seq_len] 注意力掩码
            kv_caches: 每层的 KV cache 列表

        Returns:
            (logits, new_kv_caches):
                logits: [batch, seq_len, vocab_size]
                new_kv_caches: 更新后的 KV cache 列表
        """
        # 通过基础模型
        hidden_states, new_kv_caches = self.model(
            input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            kv_caches=kv_caches,
        )

        # 计算 logits
        logits = self.lm_head(hidden_states)

        return logits, new_kv_caches

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 50,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """
        简单的贪婪生成

        Args:
            input_ids: [batch, seq_len] 输入 token IDs
            max_new_tokens: 最大生成 token 数
            temperature: 温度参数（0 表示贪婪采样）
            top_k: Top-K 采样

        Returns:
            generated_ids: [batch, seq_len + max_new_tokens]
        """
        generated_ids = input_ids
        use_sampling = temperature > 0

        # Prefill 阶段
        logits, kv_caches = self(input_ids)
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

        # Decode 阶段（逐个生成）
        for _ in range(max_new_tokens - 1):
            logits, kv_caches = self(
                next_token,
                kv_caches=kv_caches,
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

        return generated_ids
