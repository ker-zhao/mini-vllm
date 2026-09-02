"""
端到端测试脚本：测试Model Loader是否能正常工作
"""

from pathlib import Path

import pytest

from minillm import load_model

# 使用相对于用户目录的路径
MODEL_PATH = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--Qwen--Qwen-1_8B"
    / "snapshots"
    / "fa6e214ccbbc6a55235c26ef406355b6bfdf5eed"
)


@pytest.mark.slow
@pytest.mark.integration
def test_end_to_end_model_loading():
    """端到端测试：加载模型并验证"""
    if not MODEL_PATH.exists():
        pytest.skip(f"Model not found at {MODEL_PATH}")

    print(f"测试路径: {MODEL_PATH}")

    # 加载模型
    print("开始加载模型...")
    model = load_model(str(MODEL_PATH), device="cuda")

    print("模型加载成功！")
    print(f"模型类型: {type(model).__name__}")

    # 验证参数数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"总参数量: {total_params:,} ({total_params / 1e9:.2f}B)")
    assert total_params > 0, "模型参数数量应该大于0"

    # 验证权重已加载（不是全零）
    if hasattr(model, "embed_tokens"):
        embed_sum = model.embed_tokens.weight.sum().item()
        embed_name = "embed_tokens"
    elif hasattr(model, "wte"):
        embed_sum = model.wte.weight.sum().item()
        embed_name = "wte"
    else:
        embed_sum = 0
        embed_name = "unknown"

    print(f"{embed_name}权重和: {embed_sum:.4f}")
    assert abs(embed_sum) > 1e-6, "权重可能未正确加载（接近零）"

    # 检查第一层的权重
    if hasattr(model, "layers"):
        first_layer = model.layers[0]
    elif hasattr(model, "h"):
        first_layer = model.h[0]
    else:
        first_layer = None

    if first_layer:
        # 尝试不同的权重名称
        if hasattr(first_layer, "self_attn") and hasattr(first_layer.self_attn, "c_attn"):
            first_layer_weight = first_layer.self_attn.c_attn.weight.sum().item()
            layer_name = "self_attn.c_attn"
        elif hasattr(first_layer, "self_attn_q_proj"):
            first_layer_weight = first_layer.self_attn_q_proj.weight.sum().item()
            layer_name = "self_attn_q_proj"
        elif hasattr(first_layer, "attn_c_attn"):
            first_layer_weight = first_layer.attn_c_attn.weight.sum().item()
            layer_name = "attn_c_attn"
        else:
            first_layer_weight = 0
            layer_name = "unknown"
        print(f"第一层{layer_name}权重和: {first_layer_weight:.4f}")
        assert abs(first_layer_weight) > 1e-6, "第一层权重可能未正确加载"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
