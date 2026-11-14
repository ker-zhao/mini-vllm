from collections.abc import Generator
from typing import cast

import torch
import torch.nn as nn

from minivllm.config import ModelConfig
from minivllm.distributed.tp_layers import ParallelLMHead, VocabParallelEmbedding
from minivllm.layers.attention_utils import make_causal_mask
from minivllm.layers.rms_norm import RMSNorm
from minivllm.models.base_model import BaseModel, PastKeyValues
from minivllm.models.qwen.attention import build_paged_position_ids
from minivllm.models.qwen.decoder import QwenDecoderLayer
from minivllm.utils import init_logger

logger = init_logger(__name__)


class QWenLMHeadModel(BaseModel):
    """
    Qwen 模型（模块化版本）

    支持 Qwen (QWenLMHeadModel) 架构
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # Qwen 使用 wte 作为 embedding 的名字。
        # 张量并行下按词表维切分：token id 落在别的 rank 范围时由该层内部
        # mask 掉再 all-reduce，因此调用方无需关心。
        self.wte = VocabParallelEmbedding(config.vocab_size, config.hidden_size)

        # Transformer 层
        self.layers = nn.ModuleList(
            [QwenDecoderLayer(config, idx) for idx in range(config.num_hidden_layers)]
        )

        # Final norm
        self.ln_f = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # Qwen 的 lm_head。按词表维切分，输出 logits 是本 rank 的分片，
        # 需要由 ModelRunner 在采样前 all-gather 回全量。
        self.lm_head = ParallelLMHead(config.hidden_size, config.vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
        block_tables: torch.Tensor | None = None,
        context_lens: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        last_token_logits: bool = False,
        decode_query_count: int | None = None,
        max_prefill_query_len: int | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]] | None]:
        """
        完整的前向传播

        Args:
            input_ids: [batch_size, seq_length] 或 [num_tokens] (paged attention)
            attention_mask: [batch_size, seq_length] 可选
            past_key_values: KV Cache，每层的 (key, value) tuple (传统方式或 paged attention)
            use_cache: 是否返回 KV Cache
            block_tables: [batch_size, max_num_blocks] (paged attention)
            context_lens: [batch_size] (paged attention)
            cu_seqlens: [batch_size + 1] (paged attention, cumulative sequence lengths)
            last_token_logits: 只对每条序列最后一个 token 做 lm_head（paged 路径），
                避免为 prefill 的全部 token 生成完整词表 logits
            decode_query_count: 混合批中前多少个序列是 decode（paged 路径）
            max_prefill_query_len: prefill 段最长 query 长度，用于确定 grid

        Returns:
            logits: [batch_size, seq_length, vocab_size]、[num_tokens, vocab_size] 或
                [batch_size, vocab_size]（last_token_logits=True）；
                张量并行下最后一维是本 rank 的分片（vocab_size / tp_size），
                由 ModelRunner 负责 all-gather
            new_past_key_values: 更新后的 KV Cache (如果 use_cache=True)
        """
        device = input_ids.device

        # 检测输入形状
        paged_position_ids = None
        if input_ids.dim() == 1:
            # Paged attention: [num_tokens]
            hidden_states = self.wte(input_ids)  # [num_tokens, hidden_size]
            causal_mask = None  # Paged attention 不使用 attention_mask
            if cu_seqlens is not None and context_lens is not None:
                # 每个 token 的绝对位置只算一次，避免每层重复构建并触发
                # repeat_interleave 内部的隐式同步。
                paged_position_ids = build_paged_position_ids(
                    cu_seqlens, context_lens, input_ids.shape[0]
                )
        else:
            # 传统方式: [batch_size, seq_length]
            batch_size, seq_length = input_ids.shape

            # 1. Embedding
            hidden_states = self.wte(input_ids)

            # 2. 计算实际的序列长度（包括 past）
            past_length = 0
            if past_key_values is not None and len(past_key_values) > 0:
                past_length = past_key_values[0][0].shape[2]  # key shape: [batch, heads, seq, dim]

            total_length = past_length + seq_length

            # 3. 生成 causal mask
            causal_mask = make_causal_mask(seq_length, total_length, device)

            # 4. 处理 attention_mask (如果提供)
            if attention_mask is not None:
                # 转换为 4D: [batch, 1, 1, seq]
                attention_mask = attention_mask[:, None, None, :]
                attention_mask = (1.0 - attention_mask) * torch.finfo(hidden_states.dtype).min
                # 合并到 causal_mask
                causal_mask = causal_mask + attention_mask

        # 5. 通过所有层（use_cache 只控制是否收集 cache，层内始终计算新的 cache）
        new_past_key_values: PastKeyValues = []
        if block_tables is not None:
            if context_lens is None or cu_seqlens is None:
                raise ValueError("paged attention 需要 context_lens 与 cu_seqlens")
            if use_cache:
                raise ValueError("paged attention 不支持 use_cache=True")
            # Paged 模式：把“残差 add + RMSNorm”融合成单个 kernel。
            paged_residual = None
            for layer_idx, layer in enumerate(self.layers):
                layer = cast(QwenDecoderLayer, layer)
                layer_past = past_key_values[layer_idx] if past_key_values is not None else None
                if layer_past is None:
                    raise RuntimeError(f"Layer {layer_idx} 缺少 paged KV cache")
                hidden_states, paged_residual = layer.forward_paged_fused(
                    hidden_states,
                    paged_residual,
                    past_key_value=layer_past,
                    block_tables=block_tables,
                    context_lens=context_lens,
                    cu_seqlens=cu_seqlens,
                    position_ids=paged_position_ids,
                    decode_query_count=decode_query_count,
                    max_prefill_query_len=max_prefill_query_len,
                )
            # 6. 最后一次残差 add 与 ln_f 融合
            assert paged_residual is not None
            hidden_states, _ = QwenDecoderLayer._add_rms_norm(
                hidden_states, paged_residual, self.ln_f
            )
        else:
            for layer_idx, layer in enumerate(self.layers):
                layer_past = past_key_values[layer_idx] if past_key_values is not None else None
                hidden_states, new_layer_past = layer(
                    hidden_states, causal_mask, layer_past, use_cache
                )
                if use_cache:
                    if new_layer_past is None:
                        raise RuntimeError(
                            f"Layer {layer_idx} returned no KV cache with use_cache=True"
                        )
                    new_past_key_values.append(new_layer_past)

            # 6. 最后的 LayerNorm
            hidden_states = self.ln_f(hidden_states)

        # 7. LM head。paged 路径通常只需要每条序列最后一个 token 的 logits；
        # prefill 时对全部 token 做 15 万维投影会浪费大量计算和显存。
        if last_token_logits and cu_seqlens is not None and input_ids.dim() == 1:
            last_token_rows = (cu_seqlens[1:] - 1).long()
            hidden_states = hidden_states.index_select(0, last_token_rows)
        logits = self.lm_head(hidden_states)

        return logits, new_past_key_values if use_cache else None

    def load_weights(
        self, weights_iterator: Generator[tuple[str, torch.Tensor], None, None]
    ) -> set[str]:
        """加载权重（调用 loader.py 中的实现）"""
        from minivllm.models.qwen.loader import load_qwen_weights

        return load_qwen_weights(self, weights_iterator)

    def _apply_rotary_pos_emb(
        self, q: torch.Tensor, k: torch.Tensor, past_length: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        应用 RoPE 位置编码（测试辅助方法）

        Args:
            q: [batch, num_heads, seq_len, head_dim]
            k: [batch, num_heads, seq_len, head_dim]
            past_length: 之前已处理的序列长度

        Returns:
            q, k with RoPE applied
        """
        batch_size, num_heads, seq_length, head_dim = q.shape
        device = q.device

        # 生成 position_ids
        position_ids = torch.arange(
            past_length, past_length + seq_length, dtype=torch.long, device=device
        )
        position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)

        # 使用第一层的 rotary_emb
        from minivllm.models.qwen.attention import QwenAttention

        first_attn = self.layers[0].self_attn
        assert isinstance(first_attn, QwenAttention)
        cos, sin = first_attn.rotary_emb(k, position_ids)

        # 应用 RoPE
        from minivllm.layers.rotary_embedding import apply_rotary_pos_emb

        q_embed, k_embed = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)

        return q_embed, k_embed

    def _make_causal_mask(
        self, query_length: int, key_length: int, device: torch.device
    ) -> torch.Tensor:
        """
        生成因果注意力mask（测试辅助方法）

        Args:
            query_length: 当前查询的长度（新 token 数量）
            key_length: key 的总长度（包括 past）
            device: 设备

        Returns:
            mask: [1, 1, query_length, key_length]
        """
        return make_causal_mask(query_length, key_length, device)
