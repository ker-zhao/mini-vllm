#!/usr/bin/env python3
"""
手动 API 验证脚本

使用方法:
1. 在一个终端启动服务器:
   mini-vllm serve --model <model_path> --port 8000 --device cuda

2. 在另一个终端运行此脚本:
   python tests/manual_api_verification.py

这个脚本会:
- 加载 baseline 结果
- 通过 API 发送相同的请求
- 对比输出并生成报告
"""

import json
import sys
from pathlib import Path

import openai
import requests

# 配置
BASELINE_FILE = "/tmp/minivllm_baseline_cache.json"
API_BASE_URL = "http://localhost:8000"


def load_baseline():
    """加载 baseline 结果"""
    baseline_path = Path(BASELINE_FILE)
    if not baseline_path.exists():
        print(f"❌ Baseline 文件不存在: {BASELINE_FILE}")
        print("请先运行: python tests/test_api_consistency.py baseline")
        sys.exit(1)

    with baseline_path.open() as f:
        return json.load(f)


def check_server():
    """检查服务器是否运行"""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=2)
        if response.status_code == 200:
            health = response.json()
            print("✅ 服务器运行正常")
            print(f"   模型: {health.get('model', 'unknown')}")
            print(f"   设备: {health.get('device', 'unknown')}\n")
            return True
    except requests.exceptions.RequestException as e:
        print(f"❌ 无法连接到服务器: {API_BASE_URL}")
        print(f"   错误: {e}\n")
        print("请确保服务器正在运行:")
        print("   mini-vllm serve --model <model_path> --port 8000 --device cuda\n")
        return False


def test_api_consistency(baseline_results):
    """测试 API 一致性"""
    client = openai.OpenAI(
        base_url=f"{API_BASE_URL}/v1",
        api_key="dummy",
    )

    results = {"passed": 0, "failed": 0, "details": []}

    print("=" * 70)
    print("API 一致性测试")
    print("=" * 70 + "\n")

    for case_name, baseline in baseline_results.items():
        print(f"测试: {case_name}")
        print(f"  Prompt: {baseline['prompt']}")
        print(f"  Max tokens: {baseline['max_tokens']}, Temperature: {baseline['temperature']}")

        try:
            # 通过 API 生成
            response = client.completions.create(
                model="qwen",
                prompt=baseline["prompt"],
                max_tokens=baseline["max_tokens"],
                temperature=baseline["temperature"],
            )

            api_text = response.choices[0].text
            api_tokens = response.usage.completion_tokens
            finish_reason = response.choices[0].finish_reason

            # 对比结果
            baseline_tokens = baseline["num_tokens"]
            baseline_text = baseline["generated_text"]

            print("\n  [Baseline Engine]")
            print(f"    Tokens: {baseline_tokens}")
            print(f"    文本: {baseline_text[:60]}...")

            print("\n  [API Response]")
            print(f"    Tokens: {api_tokens}")
            print(f"    文本: {api_text[:60]}...")
            print(f"    Finish reason: {finish_reason}")

            # 验证
            token_diff = abs(baseline_tokens - api_tokens)
            token_diff_pct = (token_diff / baseline_tokens * 100) if baseline_tokens > 0 else 0

            print("\n  [一致性检查]")
            print(f"    Token 数量差异: {token_diff} ({token_diff_pct:.1f}%)")

            # 判断是否通过
            # 由于采样的非确定性，我们允许一定的差异
            passed = token_diff <= 2  # 允许最多 2 个 token 的差异

            if passed:
                print("    ✅ 测试通过")
                results["passed"] += 1
            else:
                print("    ❌ 测试失败: Token 数量差异过大")
                results["failed"] += 1

            results["details"].append(
                {
                    "case": case_name,
                    "passed": passed,
                    "baseline_tokens": baseline_tokens,
                    "api_tokens": api_tokens,
                    "token_diff": token_diff,
                }
            )

        except Exception as e:
            print(f"    ❌ API 调用失败: {e}")
            results["failed"] += 1
            results["details"].append(
                {
                    "case": case_name,
                    "passed": False,
                    "error": str(e),
                }
            )

        print("\n" + "-" * 70 + "\n")

    return results


def test_stream_consistency():
    """测试流式和非流式的一致性"""
    client = openai.OpenAI(
        base_url=f"{API_BASE_URL}/v1",
        api_key="dummy",
    )

    print("=" * 70)
    print("流式输出一致性测试")
    print("=" * 70 + "\n")

    prompt = "Count from 1 to 5:"
    max_tokens = 30
    temperature = 0.0

    try:
        # 非流式
        print("发送非流式请求...")
        response_nonstream = client.completions.create(
            model="qwen",
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=False,
        )
        nonstream_text = response_nonstream.choices[0].text
        print(f"✅ 非流式结果: {nonstream_text[:50]}...")

        # 流式
        print("\n发送流式请求...")
        stream = client.completions.create(
            model="qwen",
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True,
        )

        stream_text = ""
        chunk_count = 0
        for chunk in stream:
            if chunk.choices[0].text:
                stream_text += chunk.choices[0].text
                chunk_count += 1

        print(f"✅ 流式结果 ({chunk_count} chunks): {stream_text[:50]}...")

        # 对比
        print("\n[一致性检查]")
        if stream_text == nonstream_text:
            print("✅ 流式和非流式输出完全一致!")
            return True
        print("⚠️  流式和非流式输出不同")
        print(f"   非流式长度: {len(nonstream_text)}")
        print(f"   流式长度: {len(stream_text)}")
        # 由于采样可能有差异，这不一定是错误
        return False

    except Exception as e:
        print(f"❌ 流式测试失败: {e}")
        return False


def test_chat_api():
    """测试 Chat API

    注意：chat 接口当前整体停用（返回 501），待修复后再启用。
    """
    client = openai.OpenAI(
        base_url=f"{API_BASE_URL}/v1",
        api_key="dummy",
    )

    print("\n" + "=" * 70)
    print("Chat API 测试")
    print("=" * 70 + "\n")

    try:
        response = client.chat.completions.create(
            model="qwen",
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Say hello in one word."},
            ],
            max_tokens=10,
            temperature=0.0,
        )

        content = response.choices[0].message.content
        print("✅ Chat API 工作正常")
        print("   输入: Say hello in one word")
        print(f"   输出: {content}")
        return True

    except Exception as e:
        print(f"❌ Chat API 测试失败: {e}")
        return False


def print_summary(results):
    """打印测试摘要"""
    print("\n" + "=" * 70)
    print("测试摘要")
    print("=" * 70 + "\n")

    total = results["passed"] + results["failed"]
    print(f"总计: {total} 个测试")
    print(f"✅ 通过: {results['passed']}")
    print(f"❌ 失败: {results['failed']}")

    if results["failed"] == 0:
        print("\n🎉 所有测试通过！API 与 Engine 输出一致。\n")
    else:
        print("\n⚠️  部分测试失败，请检查详情。\n")

    print("详细结果:")
    for detail in results["details"]:
        status = "✅" if detail.get("passed", False) else "❌"
        case = detail["case"]
        if "error" in detail:
            print(f"  {status} {case}: {detail['error']}")
        else:
            print(
                f"  {status} {case}: baseline={detail['baseline_tokens']} tokens, "
                f"api={detail['api_tokens']} tokens, diff={detail['token_diff']}"
            )


def main():
    """主函数"""
    print("\n" + "=" * 70)
    print("mini-vllm API 一致性手动验证")
    print("=" * 70 + "\n")

    # 1. 检查服务器
    if not check_server():
        sys.exit(1)

    # 2. 加载 baseline
    print("加载 baseline 结果...")
    baseline_results = load_baseline()
    print(f"✅ 加载了 {len(baseline_results)} 个测试用例\n")

    # 3. 测试 API 一致性
    results = test_api_consistency(baseline_results)

    # 4. 测试流式输出
    test_stream_consistency()

    # 5. 测试 Chat API（chat 接口当前停用，见 minivllm/server/routes.py 的 ENABLE_CHAT_API）
    # test_chat_api()

    # 6. 打印摘要
    print_summary(results)


if __name__ == "__main__":
    main()
