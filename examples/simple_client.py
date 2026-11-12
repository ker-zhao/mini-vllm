"""
简单的客户端示例

展示如何使用 mini-vllm 的 OpenAI 兼容接口（仅 /v1/completions）：

    python examples/simple_client.py         # 批量补全
    python examples/simple_client.py chat    # 交互式多轮补全（手动拼接历史）
"""

import openai


def simple_chat():
    """
    交互式多轮生成。

    服务端只有 completion 接口，没有 chat 模板，因此历史由客户端拼成纯文本
    prompt——这也正好说明 chat 接口本质上就是"拼 prompt + 解析回复"。
    """
    client = openai.OpenAI(
        base_url="http://localhost:8000/v1",
        api_key="dummy",
    )

    print("=" * 60)
    print("交互式生成（输入 quit 退出）")
    print("=" * 60)

    history = ""

    while True:
        user_input = input("\nYou: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ["quit", "exit", "bye"]:
            print("Goodbye!")
            break

        prompt = f"{history}User: {user_input}\nAssistant:"
        print("Assistant: ", end="", flush=True)

        reply = ""
        stream = client.completions.create(
            model="qwen",
            prompt=prompt,
            max_tokens=200,
            temperature=0.7,
            stream=True,
        )

        for chunk in stream:
            text = chunk.choices[0].text
            if text:
                print(text, end="", flush=True)
                reply += text

        print()
        history = f"{prompt}{reply}\n"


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
    """主函数：默认批量补全；传 chat 走交互式多轮生成"""
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "chat":
        simple_chat()
    else:
        batch_completion()


if __name__ == "__main__":
    main()
