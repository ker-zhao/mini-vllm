import httpx
import openai

# 配置客户端
#
# trust_env=False：httpx 默认会读取 HTTP_PROXY / ALL_PROXY 等环境变量，把对
# localhost:8000 的请求也发给本机代理（常见于 Clash 之类的 7892 端口），
# 表现为 openai.InternalServerError: Error code: 502。这里显式关掉；
# 另一种等价做法是给 shell 设 NO_PROXY=localhost,127.0.0.1。
client = openai.OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="dummy",
    http_client=httpx.Client(trust_env=False),
)

# # Chat Completion（当前停用：/v1/chat/completions 返回 501，待修复后再启用）
# response = client.chat.completions.create(
#     model="qwen",
#     messages=[
#         {"role": "system", "content": "You are a Japanese translator."},
#         {"role": "user", "content": "中国的首都是什么？"},
#     ],
#     max_tokens=100,
#     temperature=0.0,
# )

# print(response.choices[0].message.content)
# print("#" * 60)

# 流式输出（同样是 chat 接口，当前停用中）
# stream = client.chat.completions.create(
#     model="qwen",
#     messages=[{"role": "user", "content": "中国的首都是"}],
#     stream=True,
#     temperature=0.0,
# )

# for chunk in stream:
#     if chunk.choices[0].delta.content:
#         print(chunk.choices[0].delta.content, end="")
# print("\n" + "#" * 60)

# # Completion
response = client.completions.create(
    model="qwen-1.8b", prompt="中国的首都是", max_tokens=150, temperature=0.0
)

print(response.choices[0].text)
print("#" * 60)

# Completion steam

stream = client.completions.create(
    model="qwen-1.8b",
    prompt="中国的首都是",
    max_tokens=150,
    stream=True,
    temperature=0.0,
)

for chunk in stream:
    if chunk.choices[0].text:
        print(chunk.choices[0].text, end="")
print("\n" + "#" * 60)
