"""
测试 miniLLM HTTP 服务器

确保服务器正在运行：
    minillm serve --model /path/to/model --port 8000
"""

import openai


def test_chat_completion():
    """测试 Chat Completion API

    注意：chat 接口当前整体停用（返回 501），待修复后再启用。
    """
    print("\n" + "=" * 60)
    print("测试 Chat Completion API")
    print("=" * 60)

    client = openai.OpenAI(
        base_url="http://localhost:8000/v1",
        api_key="dummy",
    )

    response = client.chat.completions.create(
        model="qwen",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is 2+2?"},
        ],
        max_tokens=50,
        temperature=0.7,
    )

    print(f"Response: {response.choices[0].message.content}")
    print(f"Tokens: {response.usage.completion_tokens}")


def test_chat_completion_stream():
    """测试流式 Chat Completion

    注意：chat 接口当前整体停用（返回 501），待修复后再启用。
    """
    print("\n" + "=" * 60)
    print("测试流式 Chat Completion")
    print("=" * 60)

    client = openai.OpenAI(
        base_url="http://localhost:8000/v1",
        api_key="dummy",
    )

    print("Response: ", end="", flush=True)

    stream = client.chat.completions.create(
        model="qwen",
        messages=[
            {"role": "user", "content": "Write a short poem about coding."},
        ],
        max_tokens=100,
        temperature=0.8,
        stream=True,
    )

    for chunk in stream:
        if chunk.choices[0].delta.content:
            print(chunk.choices[0].delta.content, end="", flush=True)

    print("\n")


def test_completion():
    """测试 Completion API"""
    print("\n" + "=" * 60)
    print("测试 Completion API")
    print("=" * 60)

    client = openai.OpenAI(
        base_url="http://localhost:8000/v1",
        api_key="dummy",
    )

    response = client.completions.create(
        model="qwen",
        prompt="Once upon a time",
        max_tokens=50,
        temperature=0.7,
    )

    print(f"Response: {response.choices[0].text}")
    print(f"Tokens: {response.usage.completion_tokens}")


def test_health_check():
    """测试健康检查"""
    print("\n" + "=" * 60)
    print("测试健康检查")
    print("=" * 60)

    import requests

    response = requests.get("http://localhost:8000/health")
    health = response.json()

    print(f"Status: {health['status']}")
    print(f"Model: {health.get('model', 'N/A')}")
    print(f"Device: {health.get('device', 'N/A')}")


def test_stats():
    """测试统计信息"""
    print("\n" + "=" * 60)
    print("测试统计信息")
    print("=" * 60)

    import requests

    response = requests.get("http://localhost:8000/stats")
    stats = response.json()

    print("Engine Stats:")
    for key, value in stats["engine"].items():
        print(f"  {key}: {value}")

    print("\nService Stats:")
    for key, value in stats["service"].items():
        print(f"  {key}: {value}")


def test_models_list():
    """测试模型列表"""
    print("\n" + "=" * 60)
    print("测试模型列表")
    print("=" * 60)

    import requests

    response = requests.get("http://localhost:8000/v1/models")
    models = response.json()

    print(f"Available models: {len(models['data'])}")
    for model in models["data"]:
        print(f"  - {model['id']}")


def main():
    """运行所有测试"""
    print("=" * 60)
    print("miniLLM API 测试")
    print("=" * 60)
    print("\n确保服务器正在运行:")
    print("  minillm serve --model /path/to/model --port 8000\n")

    try:
        # 基础测试
        test_health_check()
        test_models_list()

        # API 测试
        # chat 接口当前停用（见 minillm/server/routes.py 的 ENABLE_CHAT_API），
        # 恢复后再把下面两行打开
        # test_chat_completion()
        # test_chat_completion_stream()
        test_completion()

        # 统计信息
        test_stats()

        print("\n" + "=" * 60)
        print("✓ 所有测试完成！")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        print("\n请检查:")
        print("1. 服务器是否正在运行")
        print("2. 端口是否正确 (默认 8000)")
        print("3. 是否安装了 openai 包: pip install openai")


if __name__ == "__main__":
    main()
