import torch


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    用于 GQA (Grouped Query Attention) 的 KV 重复

    将 (batch, num_key_value_heads, seqlen, head_dim)
    扩展为 (batch, num_attention_heads, seqlen, head_dim)

    等价于 torch.repeat_interleave(x, dim=1, repeats=n_rep)

    Args:
        hidden_states: [batch, num_key_value_heads, seq_len, head_dim]
        n_rep: 重复次数 (num_attention_heads // num_key_value_heads)

    Returns:
        expanded: [batch, num_attention_heads, seq_len, head_dim]
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def make_causal_mask(
    query_length: int,
    key_length: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    生成因果注意力 mask（causal attention mask）

    用于自回归生成，确保当前 token 只能看到它之前的 token

    Args:
        query_length: 当前查询的长度（新 token 数量）
        key_length: key 的总长度（包括 past）
        device: 设备
        dtype: 数据类型

    Returns:
        mask: [1, 1, query_length, key_length]
              值为 0 的位置可以关注，值为 -inf 的位置被 mask

    Examples:
        >>> # Prefill 阶段 (query_length=4, key_length=4)
        >>> mask = make_causal_mask(4, 4, device, dtype)
        >>> # mask[0, 0] = [[0, -inf, -inf, -inf],
        >>> #                [0,    0, -inf, -inf],
        >>> #                [0,    0,    0, -inf],
        >>> #                [0,    0,    0,    0]]

        >>> # Decode 阶段 (query_length=1, key_length=5, 有 past)
        >>> mask = make_causal_mask(1, 5, device, dtype)
        >>> # mask[0, 0] = [[0, 0, 0, 0, 0]]  # 可以看到所有之前的 token
    """
    # 创建 causal mask
    mask = torch.zeros((query_length, key_length), device=device, dtype=dtype)

    if query_length > 1:
        # Prefill 阶段：需要标准的 causal mask
        mask = torch.triu(
            torch.full((query_length, query_length), float("-inf"), device=device, dtype=dtype),
            diagonal=1,
        )
        # 如果有 past，需要在左边添加全 0（可以看到所有 past）
        if key_length > query_length:
            past_mask = torch.zeros(
                (query_length, key_length - query_length), device=device, dtype=dtype
            )
            mask = torch.cat([past_mask, mask], dim=-1)
    # else: Decode 阶段（query_length=1）, mask 已经全为 0，可以看到所有之前的 token

    # 扩展为 4D: [1, 1, query_length, key_length]
    return mask.unsqueeze(0).unsqueeze(0)
