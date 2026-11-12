"""
Qwen-1.8B 模型对比测试脚本
==============================

此脚本用于对比 Mini-VLLM 实现的 Qwen-1.8B 模型与 Hugging Face 官方实现的输出一致性。

测试内容
--------
1. 简单文本 Logits 对比
2. 多文本 Logits 对比（中英文、代码、数字等）
3. 生成结果对比（逐 token 生成）
4. 随机输入对比（不同序列长度）
5. 批处理对比
6. 概率分布对比（Top-k tokens）

环境要求
--------
由于 Qwen-1.8B 第一代模型需要较旧版本的依赖包，建议使用独立的虚拟环境。

必需依赖：
- torch
- transformers
- einops
- transformers_stream_generator

运行方法
--------

方法 1：使用现有的 Qwen 环境（推荐）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
如果已有配置好的 Qwen 环境，直接使用：

    /path/to/qwen_venv/bin/python tests/compare_qwen_with_hf.py

例如：
    /home/ker/code/Learn_AI_Infra/week5/llm/.venv_qwen/bin/python tests/compare_qwen_with_hf.py

方法 2：在当前环境中运行
~~~~~~~~~~~~~~~~~~~~~~
先安装依赖（可能与其他包冲突）：

    pip install einops transformers_stream_generator
    python tests/compare_qwen_with_hf.py

设备支持
--------
- 自动检测 CUDA，如果不可用则使用 CPU
- CPU 模式下运行时间较长（约 1-2 分钟）
- CUDA 模式下运行更快

模型路径
--------
默认模型路径：
    ~/.cache/huggingface/hub/models--Qwen--Qwen-1_8B/snapshots/fa6e214ccbbc6a55235c26ef406355b6bfdf5eed

如需修改，请编辑脚本中的 QWEN_PATH 变量。

预期结果
--------
所有 6 个测试应该通过，差异应在浮点精度范围内：
- 最大差异 < 1e-4
- 平均差异 < 1e-5
- 生成结果完全一致

输出示例
--------
    🎉 所有测试通过！Mini-VLLM 实现与 HF 完全一致！
    总计: 6/6 测试通过

"""

import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 添加当前项目到 Python 路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from minivllm import load_model

# 测试使用的模型路径
QWEN_PATH = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--Qwen--Qwen-1_8B"
    / "snapshots"
    / "fa6e214ccbbc6a55235c26ef406355b6bfdf5eed"
)


def load_models():
    """加载两个模型进行对比"""
    print("=" * 80)
    print("加载模型中...")
    print("=" * 80)

    if not QWEN_PATH.exists():
        print(f"❌ 模型未找到: {QWEN_PATH}")
        sys.exit(1)

    # 检测设备
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n使用设备: {device}")

    print("\n[1/3] 加载 Mini-VLLM 模型...")
    our_model = load_model(str(QWEN_PATH), device=device)
    our_model.eval()

    print("\n[2/3] 加载 Hugging Face 模型...")
    hf_model = AutoModelForCausalLM.from_pretrained(
        str(QWEN_PATH),
        device_map=device,
        trust_remote_code=True,
        torch_dtype=torch.float32,
    )
    hf_model.eval()

    print("\n[3/3] 加载 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        str(QWEN_PATH),
        trust_remote_code=True,
    )

    # 设置 pad_token 为 eos_token（如果没有设置）
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print("  设置 pad_token = eos_token")

    print("\n✓ 所有模型加载完成\n")
    return our_model, hf_model, tokenizer, device


def test_logits_comparison_simple(our_model, hf_model, tokenizer, device):
    """测试简单输入的 logits 对比"""
    print("=" * 80)
    print("测试 1: 简单文本 Logits 对比")
    print("=" * 80)

    text = "Hello, how are you?"
    input_ids = tokenizer.encode(text, return_tensors="pt").to(device)

    print(f"测试文本: {text}")
    print(f"Input IDs shape: {input_ids.shape}")

    with torch.no_grad():
        our_logits, _ = our_model(input_ids)
        hf_outputs = hf_model(input_ids)
        hf_logits = hf_outputs.logits

    print(f"Our logits shape: {our_logits.shape}")
    print(f"HF logits shape: {hf_logits.shape}")

    assert our_logits.shape == hf_logits.shape, (
        f"❌ Shape mismatch: ours {our_logits.shape} vs HF {hf_logits.shape}"
    )

    max_diff = (our_logits - hf_logits).abs().max().item()
    mean_diff = (our_logits - hf_logits).abs().mean().item()

    print("\n差异统计:")
    print(f"  最大差异: {max_diff:.6e}")
    print(f"  平均差异: {mean_diff:.6e}")

    if max_diff < 1e-4 and mean_diff < 1e-5:
        print("\n✅ 测试通过！\n")
        return True
    print("\n❌ 测试失败！差异过大\n")
    return False


def test_logits_comparison_multiple_texts(our_model, hf_model, tokenizer, device):
    """测试多个不同文本的 logits 对比"""
    print("=" * 80)
    print("测试 2: 多文本 Logits 对比")
    print("=" * 80)

    test_texts = [
        "你好",
        "The quick brown fox",
        "1 + 1 = 2",
        "def hello():",
        "北京",
    ]

    all_passed = True

    for i, text in enumerate(test_texts, 1):
        print(f"\n[{i}/{len(test_texts)}] 测试文本: {text}")
        input_ids = tokenizer.encode(text, return_tensors="pt").to(device)

        with torch.no_grad():
            our_logits, _ = our_model(input_ids)
            hf_logits = hf_model(input_ids).logits

        max_diff = (our_logits - hf_logits).abs().max().item()
        mean_diff = (our_logits - hf_logits).abs().mean().item()

        print(f"  最大差异: {max_diff:.6e}, 平均差异: {mean_diff:.6e}")

        if max_diff >= 1e-4 or mean_diff >= 1e-5:
            print("  ❌ 差异过大")
            all_passed = False
        else:
            print("  ✓ 通过")

    if all_passed:
        print("\n✅ 所有文本测试通过！\n")
    else:
        print("\n❌ 部分文本测试失败\n")

    return all_passed


def test_generation_comparison(our_model, hf_model, tokenizer, device):
    """测试生成结果对比"""
    print("=" * 80)
    print("测试 3: 生成结果对比")
    print("=" * 80)

    prompt = "今天天气很"
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)

    print(f"生成测试 Prompt: {prompt}")
    print(f"Input IDs: {input_ids.tolist()}")

    max_new_tokens = 10

    print(f"\n开始生成 {max_new_tokens} 个 tokens...")

    # 我们的模型生成
    our_input_ids = input_ids.clone()
    our_generated = []

    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits, _ = our_model(our_input_ids)
            next_token = logits[0, -1, :].argmax()
            our_generated.append(next_token.item())
            our_input_ids = torch.cat([our_input_ids, next_token.unsqueeze(0).unsqueeze(0)], dim=1)

    # HF 模型生成
    hf_input_ids = input_ids.clone()
    hf_generated = []

    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits = hf_model(hf_input_ids).logits
            next_token = logits[0, -1, :].argmax()
            hf_generated.append(next_token.item())
            hf_input_ids = torch.cat([hf_input_ids, next_token.unsqueeze(0).unsqueeze(0)], dim=1)

    print(f"\n我们的生成 token IDs: {our_generated}")
    print(f"HF 生成 token IDs:     {hf_generated}")

    # 解码查看文本
    our_text = tokenizer.decode(our_generated)
    hf_text = tokenizer.decode(hf_generated)

    print(f"\n我们的生成文本: {our_text}")
    print(f"HF 生成文本:     {hf_text}")

    # 检查生成的 token 是否一致
    if our_generated == hf_generated:
        print("\n✅ 生成结果完全一致！\n")
        return True
    print("\n❌ 生成结果不一致！")
    # 找出第一个不同的位置
    for i, (our_tok, hf_tok) in enumerate(zip(our_generated, hf_generated, strict=False)):
        if our_tok != hf_tok:
            print(f"  第 {i + 1} 个 token 不同: ours={our_tok}, HF={hf_tok}")
            break
    print()
    return False


def test_random_input_comparison(our_model, hf_model, tokenizer, device):
    """测试随机输入的对比"""
    print("=" * 80)
    print("测试 4: 随机输入对比")
    print("=" * 80)

    vocab_size = our_model.config.vocab_size
    all_passed = True

    for seq_length in [1, 5, 10, 20]:
        print(f"\n测试序列长度: {seq_length}")

        input_ids = torch.randint(0, vocab_size, (1, seq_length), device=device)

        with torch.no_grad():
            our_logits, _ = our_model(input_ids)
            hf_logits = hf_model(input_ids).logits

        max_diff = (our_logits - hf_logits).abs().max().item()
        mean_diff = (our_logits - hf_logits).abs().mean().item()

        print(f"  最大差异: {max_diff:.6e}, 平均差异: {mean_diff:.6e}")

        if max_diff >= 1e-4 or mean_diff >= 1e-5:
            print("  ❌ 差异过大")
            all_passed = False
        else:
            print("  ✓ 通过")

    if all_passed:
        print("\n✅ 所有随机输入测试通过！\n")
    else:
        print("\n❌ 部分随机输入测试失败\n")

    return all_passed


def test_batch_comparison(our_model, hf_model, tokenizer, device):
    """测试批处理的对比"""
    print("=" * 80)
    print("测试 5: 批处理对比")
    print("=" * 80)

    texts = [
        "你好，世界",
        "Hello world",
        "The quick brown fox",
    ]

    # 逐个编码，避免 padding 问题
    print(f"批处理大小: {len(texts)}")
    all_passed = True

    for i, text in enumerate(texts, 1):
        print(f"\n[{i}/{len(texts)}] 测试文本: {text}")

        inputs = tokenizer(text, return_tensors="pt").to(device)
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask", None)

        with torch.no_grad():
            if attention_mask is not None:
                our_logits, _ = our_model(input_ids, attention_mask=attention_mask)
                hf_logits = hf_model(input_ids, attention_mask=attention_mask).logits
            else:
                our_logits, _ = our_model(input_ids)
                hf_logits = hf_model(input_ids).logits

        max_diff = (our_logits - hf_logits).abs().max().item()
        mean_diff = (our_logits - hf_logits).abs().mean().item()

        print(f"  最大差异: {max_diff:.6e}, 平均差异: {mean_diff:.6e}")

        if max_diff >= 1e-4 or mean_diff >= 1e-5:
            print("  ❌ 差异过大")
            all_passed = False
        else:
            print("  ✓ 通过")

    if all_passed:
        print("\n✅ 批处理测试通过！\n")
    else:
        print("\n❌ 批处理测试失败！\n")

    return all_passed


def test_next_token_probabilities(our_model, hf_model, tokenizer, device):
    """测试下一个 token 的概率分布是否一致"""
    print("=" * 80)
    print("测试 6: 下一个 Token 概率分布对比")
    print("=" * 80)

    text = "北京是中国的"
    input_ids = tokenizer.encode(text, return_tensors="pt").to(device)

    print(f"测试文本: {text}")

    with torch.no_grad():
        our_logits, _ = our_model(input_ids)
        hf_logits = hf_model(input_ids).logits

    our_last_logits = our_logits[0, -1, :]
    hf_last_logits = hf_logits[0, -1, :]

    our_probs = torch.softmax(our_last_logits, dim=-1)
    hf_probs = torch.softmax(hf_last_logits, dim=-1)

    k = 10
    our_top_k = torch.topk(our_probs, k)
    hf_top_k = torch.topk(hf_probs, k)

    print(f"\n我们的模型 Top-{k} tokens:")
    for i in range(k):
        token_id = our_top_k.indices[i].item()
        prob = our_top_k.values[i].item()
        token = tokenizer.decode([token_id])
        print(f"  {i + 1}. '{token}' (ID: {token_id}, prob: {prob:.4f})")

    print(f"\nHF 模型 Top-{k} tokens:")
    for i in range(k):
        token_id = hf_top_k.indices[i].item()
        prob = hf_top_k.values[i].item()
        token = tokenizer.decode([token_id])
        print(f"  {i + 1}. '{token}' (ID: {token_id}, prob: {prob:.4f})")

    top_token_match = our_top_k.indices[0] == hf_top_k.indices[0]
    prob_diff = (our_probs - hf_probs).abs().max().item()

    print(f"\nTop token 是否一致: {'✓' if top_token_match else '✗'}")
    print(f"概率分布最大差异: {prob_diff:.6e}")

    if top_token_match and prob_diff < 1e-4:
        print("\n✅ 概率分布测试通过！\n")
        return True
    print("\n❌ 概率分布测试失败！\n")
    return False


def main():
    print("\n" + "=" * 80)
    print("Qwen-1.8B 模型对比测试")
    print("Mini-VLLM vs Hugging Face 官方实现")
    print("=" * 80 + "\n")

    # 加载模型
    our_model, hf_model, tokenizer, device = load_models()

    # 运行所有测试
    results = []

    try:
        results.append(
            (
                "简单文本 Logits 对比",
                test_logits_comparison_simple(our_model, hf_model, tokenizer, device),
            )
        )
        results.append(
            (
                "多文本 Logits 对比",
                test_logits_comparison_multiple_texts(our_model, hf_model, tokenizer, device),
            )
        )
        results.append(
            ("生成结果对比", test_generation_comparison(our_model, hf_model, tokenizer, device))
        )
        results.append(
            ("随机输入对比", test_random_input_comparison(our_model, hf_model, tokenizer, device))
        )
        results.append(
            ("批处理对比", test_batch_comparison(our_model, hf_model, tokenizer, device))
        )
        results.append(
            ("概率分布对比", test_next_token_probabilities(our_model, hf_model, tokenizer, device))
        )

    finally:
        # 清理
        print("=" * 80)
        print("清理资源...")
        del our_model, hf_model, tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("✓ 清理完成")

    # 输出总结
    print("\n" + "=" * 80)
    print("测试总结")
    print("=" * 80)

    for test_name, passed in results:
        status = "✅ 通过" if passed else "❌ 失败"
        print(f"{status}  {test_name}")

    passed_count = sum(1 for _, passed in results if passed)
    total_count = len(results)

    print(f"\n总计: {passed_count}/{total_count} 测试通过")

    if passed_count == total_count:
        print("\n🎉 所有测试通过！Mini-VLLM 实现与 HF 完全一致！")
        print("=" * 80 + "\n")
        return 0
    print(f"\n⚠️  有 {total_count - passed_count} 个测试失败")
    print("=" * 80 + "\n")
    return 1


if __name__ == "__main__":
    sys.exit(main())
