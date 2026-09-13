import openai

# 配置客户端
client = openai.OpenAI(base_url="http://localhost:8000/v1", api_key="dummy")

# # Chat Completion
# response = client.chat.completions.create(
#     model="qwen",
#     messages=[
#         {"role": "system", "content": "You are a helpful assistant."},
#         {"role": "user", "content": "中国的首都是什么？"}
#     ],
#     max_tokens=100,
#     temperature=0.7
# )

# print(response.choices[0].message.content)

# # 流式输出
# stream = client.chat.completions.create(
#     model="qwen",
#     messages=[{"role": "user", "content": "中国的首都是"}],
#     stream=True
# )

# for chunk in stream:
#     if chunk.choices[0].delta.content:
#         print(chunk.choices[0].delta.content, end="")


# Completion
response = client.completions.create(
    model="qwen-1.8b", prompt="中国的首都是", max_tokens=100, temperature=0.0
)

print(response.choices[0].text)
