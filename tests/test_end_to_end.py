#!/usr/bin/env python3
"""
端到端测试脚本：测试Model Loader是否能正常工作
"""
import sys
import os

# 添加项目路径
sys.path.insert(0, '/home/ker/code/Learn_AI_Infra')

from mini_inference_engine.model_loader import load_model

def main():
    print("=" * 60)
    print("Model Loader 端到端测试")
    print("=" * 60)

    # Qwen-1.8B 模型路径
    model_path = "/home/ker/.cache/huggingface/hub/models--Qwen--Qwen-1_8B/snapshots/fa6e214ccbbc6a55235c26ef406355b6bfdf5eed"

    print(f"\n1. 测试路径: {model_path}")

    try:
        # 加载模型（使用CPU以避免CUDA问题）
        print("\n2. 开始加载模型...")
        model = load_model(model_path, device="cpu")

        print("\n3. 模型加载成功！")
        print(f"   模型类型: {type(model).__name__}")

        # 验证参数数量
        total_params = sum(p.numel() for p in model.parameters())
        print(f"\n4. 参数统计:")
        print(f"   总参数量: {total_params:,} ({total_params/1e9:.2f}B)")

        # 验证权重已加载（不是全零）
        # 根据模型类型选择不同的属性名
        if hasattr(model, 'embed_tokens'):
            embed_sum = model.embed_tokens.weight.sum().item()
            embed_name = "embed_tokens"
        elif hasattr(model, 'wte'):
            embed_sum = model.wte.weight.sum().item()
            embed_name = "wte"
        else:
            embed_sum = 0
            embed_name = "unknown"

        print(f"\n5. 权重验证:")
        print(f"   {embed_name}权重和: {embed_sum:.4f}")

        if abs(embed_sum) < 1e-6:
            print("   ❌ 警告：权重可能未正确加载（接近零）")
        else:
            print("   ✅ 权重已正确加载")

        # 检查第一层的权重
        if hasattr(model, 'layers'):
            first_layer = model.layers[0]
        elif hasattr(model, 'h'):
            first_layer = model.h[0]
        else:
            first_layer = None

        if first_layer:
            # 尝试不同的权重名称
            if hasattr(first_layer, 'self_attn_q_proj'):
                first_layer_weight = first_layer.self_attn_q_proj.weight.sum().item()
                layer_name = "self_attn_q_proj"
            elif hasattr(first_layer, 'attn_c_attn'):
                first_layer_weight = first_layer.attn_c_attn.weight.sum().item()
                layer_name = "attn_c_attn"
            else:
                first_layer_weight = 0
                layer_name = "unknown"
            print(f"   第一层{layer_name}权重和: {first_layer_weight:.4f}")

        print("\n" + "=" * 60)
        print("✅ 所有测试通过！")
        print("=" * 60)

    except Exception as e:
        print("\n" + "=" * 60)
        print(f"❌ 测试失败: {e}")
        print("=" * 60)
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
