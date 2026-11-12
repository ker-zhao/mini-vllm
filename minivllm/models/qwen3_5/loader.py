"""Qwen3.5 的权重名映射。

HF 的 checkpoint 是多模态结构（`model.language_model.*`），这里把它翻译成
mini-vllm 的参数名；不认识的名字返回 None，由加载器跳过（visual / mtp 等）。
真正的权重读写由 `DefaultModelLoader` + `Qwen3_5ForCausalLM.load_weights` 完成。
"""


def create_weight_mapping() -> dict[str, str]:
    """
    创建 HuggingFace 到 mini-vllm 的权重名称映射

    Returns:
        映射字典 {hf_key: minivllm_key}
    """
    mapping = {}

    # Qwen3.5 使用多模态架构，文本模型在 language_model 下
    # Embedding
    mapping["model.language_model.embed_tokens.weight"] = "model.embed_tokens.weight"

    # LM Head (可能在 model 或 language_model 下)
    mapping["lm_head.weight"] = "lm_head.weight"
    mapping["model.language_model.lm_head.weight"] = "lm_head.weight"  # 备选

    # Final LayerNorm
    mapping["model.language_model.norm.weight"] = "model.norm.weight"

    return mapping


def create_layer_mapping(layer_idx: int, layer_type: str) -> dict[str, str]:
    """
    为特定层创建权重映射

    Args:
        layer_idx: 层索引
        layer_type: "linear_attention" 或 "full_attention"

    Returns:
        该层的权重映射
    """
    mapping = {}
    hf_prefix = f"model.language_model.layers.{layer_idx}"
    mini_prefix = f"model.layers.{layer_idx}"

    # LayerNorm
    mapping[f"{hf_prefix}.input_layernorm.weight"] = f"{mini_prefix}.input_layernorm.weight"
    mapping[f"{hf_prefix}.post_attention_layernorm.weight"] = (
        f"{mini_prefix}.post_attention_layernorm.weight"
    )

    # MLP（所有层都有）
    mapping[f"{hf_prefix}.mlp.gate_proj.weight"] = f"{mini_prefix}.mlp.gate_proj.weight"
    mapping[f"{hf_prefix}.mlp.up_proj.weight"] = f"{mini_prefix}.mlp.up_proj.weight"
    mapping[f"{hf_prefix}.mlp.down_proj.weight"] = f"{mini_prefix}.mlp.down_proj.weight"

    if layer_type == "linear_attention":
        # GatedDeltaNet 层
        mapping[f"{hf_prefix}.linear_attn.in_proj_qkv.weight"] = (
            f"{mini_prefix}.linear_attn.in_proj_qkv.weight"
        )
        mapping[f"{hf_prefix}.linear_attn.in_proj_z.weight"] = (
            f"{mini_prefix}.linear_attn.in_proj_z.weight"
        )
        mapping[f"{hf_prefix}.linear_attn.in_proj_b.weight"] = (
            f"{mini_prefix}.linear_attn.in_proj_b.weight"
        )
        mapping[f"{hf_prefix}.linear_attn.in_proj_a.weight"] = (
            f"{mini_prefix}.linear_attn.in_proj_a.weight"
        )
        mapping[f"{hf_prefix}.linear_attn.conv1d.weight"] = (
            f"{mini_prefix}.linear_attn.conv1d.weight"
        )
        mapping[f"{hf_prefix}.linear_attn.dt_bias"] = f"{mini_prefix}.linear_attn.dt_bias"
        mapping[f"{hf_prefix}.linear_attn.A_log"] = f"{mini_prefix}.linear_attn.A_log"
        mapping[f"{hf_prefix}.linear_attn.norm.weight"] = f"{mini_prefix}.linear_attn.norm.weight"
        mapping[f"{hf_prefix}.linear_attn.out_proj.weight"] = (
            f"{mini_prefix}.linear_attn.out_proj.weight"
        )
    else:
        # Full Attention 层
        mapping[f"{hf_prefix}.self_attn.q_proj.weight"] = f"{mini_prefix}.self_attn.q_proj.weight"
        mapping[f"{hf_prefix}.self_attn.k_proj.weight"] = f"{mini_prefix}.self_attn.k_proj.weight"
        mapping[f"{hf_prefix}.self_attn.v_proj.weight"] = f"{mini_prefix}.self_attn.v_proj.weight"
        mapping[f"{hf_prefix}.self_attn.o_proj.weight"] = f"{mini_prefix}.self_attn.o_proj.weight"
        mapping[f"{hf_prefix}.self_attn.q_norm.weight"] = f"{mini_prefix}.self_attn.q_norm.weight"
        mapping[f"{hf_prefix}.self_attn.k_norm.weight"] = f"{mini_prefix}.self_attn.k_norm.weight"

        # 可选的 bias（如果有）
        if f"{hf_prefix}.self_attn.q_proj.bias" in mapping:
            mapping[f"{hf_prefix}.self_attn.q_proj.bias"] = f"{mini_prefix}.self_attn.q_proj.bias"

    return mapping
