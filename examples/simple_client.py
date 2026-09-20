"""
简单的客户端示例

展示如何使用 miniLLM API 进行推理
"""

import openai


def simple_chat():
    """简单的聊天示例"""
    client = openai.OpenAI(
        base_url="http://localhost:8000/v1",
        api_key="dummy",
    )

    print("=" * 60)
    print("简单聊天示例")
    print("=" * 60)

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
    ]

    while True:
        # 获取用户输入
        user_input = input("\nYou: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ["quit", "exit", "bye"]:
            print("Goodbye!")
            break

        # 添加用户消息
        messages.append({"role": "user", "content": user_input})

        # 调用 API
        print("Assistant: ", end="", flush=True)

        full_response = ""
        stream = client.chat.completions.create(
            model="qwen",
            messages=messages,
            max_tokens=200,
            temperature=0.7,
            stream=True,
        )

        for chunk in stream:
            if chunk.choices[0].delta.content:
                content = chunk.choices[0].delta.content
                print(content, end="", flush=True)
                full_response += content

        print()

        # 添加助手回复到历史
        messages.append({"role": "assistant", "content": full_response})


def batch_completion():
    """批量补全示例"""
    import requests

    print("\n" + "=" * 60)
    print("批量补全示例")
    print("=" * 60)

    prompts = [
        "The capital of France is",
        "The largest planet in our solar system is",
        "Python was created by",
    ]

    response = requests.post(
        "http://localhost:8000/v1/completions",
        json={
            "model": "qwen",
            "prompt": prompts,
            "max_tokens": 20,
            "temperature": 0.7,
        },
    )

    result = response.json()

    for i, choice in enumerate(result["choices"]):
        print(f"\n{i + 1}. {prompts[i]}")
        print(f"   -> {choice['text']}")


def main():
    """主函数"""
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "batch":
        batch_completion()
    else:
        simple_chat()


if __name__ == "__main__":
    main()
