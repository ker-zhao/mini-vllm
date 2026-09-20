from collections.abc import Generator
from typing import Any

import torch
import torch.nn as nn

from minillm.distributed.tp_layers import collect_weight_loaders
from minillm.utils.logger import init_logger

logger = init_logger(__name__)


def load_qwen_weights(
    model: nn.Module, weights_iterator: Generator[tuple[str, torch.Tensor], None, None]
) -> set[str]:
    """
    加载 Qwen 权重

    接入了张量并行的层（实现了 ``tp_load_weight``）会把 checkpoint 里的
    **全局权重**自己切片后写入按局部形状分配的参数；其余参数走原来的
    "形状一致就拷贝"路径。因此张量并行关闭时行为与之前完全一致。

    Args:
        model: QWenLMHeadModel 实例
        weights_iterator: HuggingFace 权重迭代器 (name, tensor)

    Returns:
        loaded_params: 已加载的参数名称集合
    """
    loaded_params = set()
    sharded_layers = collect_weight_loaders(model)

    for hf_name, tensor in weights_iterator:
        # 处理权重名称映射
        our_name = map_weight_name(hf_name)

        if our_name is None:
            # 跳过不需要的权重
            continue

        # 按局部形状切分的层自己负责校验与写入
        sharded = sharded_layers.get(our_name)
        if sharded is not None:
            layer, param_name = sharded
            try:
                layer.tp_load_weight(param_name, tensor)
            except ValueError as exc:
                logger.warning(f"Failed to load {our_name} (from {hf_name}): {exc}")
                continue
            loaded_params.add(our_name)
            continue

        # 获取对应的参数
        try:
            param = get_parameter_by_name(model, our_name)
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


def map_weight_name(hf_name: str) -> str | None:
    """
    HuggingFace 权重名 → 我们的参数名

    Qwen 的权重名称映射:
    - transformer.wte.weight -> wte.weight
    - transformer.h.0.attn.c_attn.weight -> layers.0.self_attn.c_attn.weight
    - transformer.h.0.attn.c_attn.bias -> layers.0.self_attn.c_attn.bias
    - transformer.h.0.attn.c_proj.weight -> layers.0.self_attn.c_proj.weight
    - transformer.h.0.mlp.w1.weight -> layers.0.mlp.up_proj.weight
    - transformer.h.0.mlp.w2.weight -> layers.0.mlp.gate_proj.weight
    - transformer.h.0.mlp.c_proj.weight -> layers.0.mlp.down_proj.weight
    - transformer.h.0.ln_1.weight -> layers.0.input_layernorm.weight
    - transformer.h.0.ln_2.weight -> layers.0.post_attention_layernorm.weight
    - transformer.ln_f.weight -> ln_f.weight
    - lm_head.weight -> lm_head.weight

    Args:
        hf_name: HuggingFace 权重名

    Returns:
        our_name: 模型参数名，如果跳过则返回 None
    """
    # 去掉 "transformer." 前缀
    if hf_name.startswith("transformer."):
        hf_name = hf_name[12:]

    # h -> layers
    name = hf_name.replace("h.", "layers.")

    # attn.c_attn -> self_attn.c_attn
    name = name.replace("attn.c_attn", "self_attn.c_attn")
    name = name.replace("attn.c_proj", "self_attn.c_proj")

    # MLP 权重映射（Qwen 特殊命名）
    # w1 -> up_proj, w2 -> gate_proj, c_proj -> down_proj
    name = name.replace("mlp.w1", "mlp.up_proj")
    name = name.replace("mlp.w2", "mlp.gate_proj")
    name = name.replace("mlp.c_proj", "mlp.down_proj")

    # LayerNorm
    return name.replace("ln_1", "input_layernorm").replace("ln_2", "post_attention_layernorm")


def get_parameter_by_name(model: nn.Module, name: str) -> nn.Parameter:
    """
    根据名称获取参数

    Args:
        model: 模型实例
        name: 参数名（支持嵌套，如 "layers.0.self_attn.c_attn.weight"）

    Returns:
        parameter: 参数对象

    Raises:
        AttributeError: 参数不存在
    """
    parts = name.split(".")

    obj: Any = model
    for part in parts:
        obj = obj[int(part)] if part.isdigit() else getattr(obj, part)

    return obj  # type: ignore[return-value]
