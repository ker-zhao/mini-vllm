"""
权重加载工具：从 HuggingFace checkpoint 加载权重到 miniLLM 模型

支持：
- 自动权重名称映射
- 权重形状验证
- 部分加载和调试
"""

import json
from pathlib import Path

import torch


def create_weight_mapping() -> dict[str, str]:
    """
    创建 HuggingFace 到 miniLLM 的权重名称映射

    Returns:
        映射字典 {hf_key: minillm_key}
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


def load_weights_from_hf(
    model, hf_model_path: str | Path, strict: bool = False, verbose: bool = True
) -> tuple[int, int, list]:
    """
    从 HuggingFace checkpoint 加载权重

    Args:
        model: miniLLM 模型实例
        hf_model_path: HuggingFace 模型路径
        strict: 是否严格匹配所有权重
        verbose: 是否打印详细信息

    Returns:
        (loaded_count, total_count, missing_keys)
    """
    print(f"\n{'=' * 80}")
    print("从 HuggingFace checkpoint 加载权重")
    print(f"路径: {hf_model_path}")
    print(f"{'=' * 80}\n")

    # 加载 HuggingFace 模型的 state_dict
    hf_model_path = Path(hf_model_path)

    # 尝试加载 pytorch_model.bin 或 model.safetensors
    hf_state_dict = None

    # 查找可能的模型文件
    if (hf_model_path / "pytorch_model.bin").exists():
        print("加载 pytorch_model.bin...")
        hf_state_dict = torch.load(hf_model_path / "pytorch_model.bin", map_location="cpu")
    elif (hf_model_path / "model.safetensors").exists():
        print("加载 model.safetensors...")
        try:
            from safetensors.torch import load_file

            hf_state_dict = load_file(hf_model_path / "model.safetensors")
        except ImportError:
            print("警告: safetensors 未安装，请使用 pip install safetensors")
            return 0, 0, []
    else:
        # 查找分片的 safetensors 文件（如 model.safetensors-00001-of-00001.safetensors）
        safetensors_files = list(hf_model_path.glob("model.safetensors*.safetensors"))

        if safetensors_files:
            print(f"找到 {len(safetensors_files)} 个 safetensors 文件")
            try:
                from safetensors.torch import load_file

                hf_state_dict = {}
                for sf_file in sorted(safetensors_files):
                    print(f"加载 {Path(sf_file).name}...")
                    shard_dict = load_file(sf_file)
                    hf_state_dict.update(shard_dict)
            except ImportError:
                print("警告: safetensors 未安装，请使用 pip install safetensors")
                return 0, 0, []
        else:
            print(f"错误: 在 {hf_model_path} 中找不到模型文件")
            return 0, 0, []

    print(f"HuggingFace 模型包含 {len(hf_state_dict)} 个参数\n")

    # 获取 miniLLM 模型的 state_dict
    mini_state_dict = model.state_dict()
    print(f"miniLLM 模型包含 {len(mini_state_dict)} 个参数\n")

    # 读取配置以获取 layer_types
    config_path = hf_model_path / "config.json"
    with config_path.open() as f:
        config = json.load(f)

    # 处理多模态配置（提取 text_config）
    if "text_config" in config:
        config = config["text_config"]

    layer_types = config.get("layer_types", [])
    num_layers = config.get("num_hidden_layers", len(layer_types))

    # 生成完整的权重映射
    full_mapping = create_weight_mapping()

    # 为每一层生成映射
    for layer_idx in range(num_layers):
        layer_type = layer_types[layer_idx] if layer_idx < len(layer_types) else "linear_attention"
        layer_mapping = create_layer_mapping(layer_idx, layer_type)
        full_mapping.update(layer_mapping)

    # 执行权重加载
    loaded_count = 0
    missing_keys = []
    shape_mismatch = []
    used_hf_keys = set()  # 记录已使用的 HF 参数
    loaded_keys = set()

    for hf_key, mini_key in full_mapping.items():
        if hf_key in hf_state_dict:
            used_hf_keys.add(hf_key)  # 标记为已使用
            loaded_keys.add(mini_key)
            if mini_key in mini_state_dict:
                hf_weight = hf_state_dict[hf_key]
                mini_weight = mini_state_dict[mini_key]

                # 检查形状是否匹配
                if hf_weight.shape == mini_weight.shape:
                    mini_state_dict[mini_key] = hf_weight
                    loaded_count += 1
                    if verbose:
                        print(f"✅ {mini_key}: {hf_weight.shape}")
                else:
                    shape_mismatch.append((mini_key, hf_weight.shape, mini_weight.shape))
                    if verbose:
                        print(
                            f"⚠️  {mini_key}: 形状不匹配 HF={hf_weight.shape} vs Mini={mini_weight.shape}"
                        )
            else:
                missing_keys.append(mini_key)
                if verbose:
                    print(f"❌ miniLLM 中找不到: {mini_key}")
        else:
            if verbose:
                print(f"⚠️  HuggingFace 中找不到: {hf_key}")

    # 找出miniLLM中存在但未加载的参数
    unloaded_mini_keys = set(mini_state_dict.keys()) - loaded_keys

    # 找出 HF 中存在但未使用的参数
    unused_hf_keys = set(hf_state_dict.keys()) - used_hf_keys

    # 加载权重到模型
    model.load_state_dict(mini_state_dict, strict=strict)

    print(f"\n{'=' * 80}")
    print("权重加载完成")
    print(f"{'=' * 80}")
    print(f"✅ 成功加载: {loaded_count}/{len(mini_state_dict)} 个参数")

    if shape_mismatch:
        print(f"⚠️  形状不匹配: {len(shape_mismatch)} 个")
        for key, hf_shape, mini_shape in shape_mismatch[:5]:  # 只显示前5个
            print(f"   {key}: HF{hf_shape} vs Mini{mini_shape}")

    if missing_keys:
        print(f"❌ 缺失的键: {len(missing_keys)} 个")
        for key in missing_keys[:5]:  # 只显示前5个
            print(f"   {key}")

    # 显示 miniLLM 中未加载的参数
    if unloaded_mini_keys:
        print(f"\n📋 miniLLM 中存在但未加载的参数: {len(unloaded_mini_keys)} 个")
        print(f"{'=' * 80}")
        for key in sorted(unloaded_mini_keys):
            shape = mini_state_dict[key].shape
            print(f"  - {key}: {shape}")

    # 显示 HF 中未使用的参数
    if unused_hf_keys:
        print(f"\n📋 HuggingFace 中存在但未映射到 miniLLM 的参数: {len(unused_hf_keys)} 个")
        print(f"{'=' * 80}")

        # 按类别分组显示
        categorized: dict[str, list[str]] = {"visual": [], "MTP": [], "bias": [], "other": []}

        for key in sorted(unused_hf_keys):
            if "visual." in key:
                categorized["visual"].append(key)
            elif "mtp." in key:
                categorized["MTP"].append(key)  # Multi Token Prediction
            elif "bias" in key:
                categorized["bias"].append(key)
            else:
                categorized["other"].append(key)

        for category, keys in categorized.items():
            if keys:
                print(f"\n[{category}] ({len(keys)} 个):")
                for key in keys[:10]:
                    shape = hf_state_dict[key].shape
                    print(f"  - {key}: {shape}")
                if len(keys) > 10:
                    print(f"  ... 还有 {len(keys) - 10} 个参数")

    print(f"\n{'=' * 80}\n")

    # 打印hf_state_dict中存在的全部key和shape
    # print("HuggingFace 中存在的全部key和shape:")
    # for key in sorted(hf_state_dict.keys()):
    #     shape = hf_state_dict[key].shape
    #     print(f"  - {key}: {shape}")
    # print(f"\n{'=' * 80}\n")

    return loaded_count, len(mini_state_dict), missing_keys
