# miniLLM API 使用指南

## 快速开始

### 1. 安装依赖

```bash
# 安装服务器依赖
pip install -e ".[server]"
```

### 2. 启动服务

```bash
# 基本启动
minillm serve --model /path/to/model

# 完整参数
minillm serve \
    --model /path/to/qwen-1.8B \
    --host 0.0.0.0 \
    --port 8000 \
    --device cuda \
    --max-concurrent 8 \
    --max-model-len 2048
```

### 3. 访问 API

服务启动后，可以访问：
- API 文档: http://localhost:8000/docs
- 健康检查: http://localhost:8000/health
- 统计信息: http://localhost:8000/stats

## API 端点

### Chat Completions (推荐)

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen-1.8B",
    "messages": [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": "Hello!"}
    ],
    "max_tokens": 100,
    "temperature": 0.7
  }'
```

### Completions

```bash
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen-1.8B",
    "prompt": "Once upon a time",
    "max_tokens": 100,
    "temperature": 0.7
  }'
```

### 流式输出

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen-1.8B",
    "messages": [{"role": "user", "content": "Write a story"}],
    "stream": true,
    "max_tokens": 200
  }'
```

## Python SDK 使用

### 使用 OpenAI SDK

```python
import openai

client = openai.OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="dummy"  # 任意值
)

# Chat Completion
response = client.chat.completions.create(
    model="qwen-1.8B",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the capital of France?"}
    ],
    max_tokens=100,
    temperature=0.7
)

print(response.choices[0].message.content)

# 流式输出
stream = client.chat.completions.create(
    model="qwen-1.8B",
    messages=[{"role": "user", "content": "Tell me a story"}],
    stream=True,
    max_tokens=200
)

for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

### 使用 requests

```python
import requests
import json

url = "http://localhost:8000/v1/chat/completions"

data = {
    "model": "qwen-1.8B",
    "messages": [
        {"role": "user", "content": "Hello!"}
    ],
    "max_tokens": 100,
    "temperature": 0.7,
    "stream": False
}

response = requests.post(url, json=data)
result = response.json()

print(result["choices"][0]["message"]["content"])
```

## 参数说明

### 通用参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `model` | string | 必需 | 模型名称 |
| `max_tokens` | integer | 128 | 最大生成 token 数 (1-2048) |
| `temperature` | float | 1.0 | 温度参数 (0-2.0) |
| `top_p` | float | 1.0 | Top-p 采样 (0-1.0) |
| `top_k` | integer | -1 | Top-k 采样 (-1 表示禁用) |
| `stream` | boolean | false | 是否流式输出 |
| `stop` | string/array | null | 停止字符串（可传多个，全部生效）|

**`stop` 语义说明**：

- 停止字符串按完整 token 序列匹配（多 token 的字符串不会只匹配其中一部分）
- 数组中同时命中多个时，取最长匹配
- **命中的停止文本不会出现在输出里**（流式与非流式一致）
- 流式为保证不泄漏停止文本，会最多延迟 `max_stop_len` 个 token

### Chat Completions 特有参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `messages` | array | 必需 | 对话历史 |

### Completions 特有参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `prompt` | string/array | 必需 | 输入提示 |
| `echo` | boolean | false | 是否回显输入 |

## 性能优化

### 1. 调整并发数

```bash
minillm serve \
    --model /path/to/model \
    --max-concurrent 16  # 增加并发数
```

### 2. 调整批次大小

```bash
minillm serve \
    --model /path/to/model \
    --max-batch-tokens 4096  # 增加批次大小
```

### 3. 使用优先级调度

```bash
minillm serve \
    --model /path/to/model \
    --scheduling-policy priority
```

## 监控和调试

### 健康检查

```bash
curl http://localhost:8000/health
```

响应示例：
```json
{
  "status": "healthy",
  "model": "qwen-1.8B",
  "device": "cuda"
}
```

### 获取统计信息

```bash
curl http://localhost:8000/stats
```

响应示例：
```json
{
  "engine": {
    "num_waiting": 0,
    "num_running": 2,
    "num_finished": 100
  },
  "service": {
    "total_requests": 100,
    "total_tokens_generated": 5000,
    "total_time": 120.5,
    "avg_tokens_per_second": 41.5
  }
}
```

### 重置统计信息

```bash
curl -X POST http://localhost:8000/stats/reset
```

## 故障排除

### 端口已被占用

```bash
# 使用不同端口
minillm serve --model /path/to/model --port 8001
```

### 内存不足

```bash
# 减少并发数和批次大小
minillm serve \
    --model /path/to/model \
    --max-concurrent 4 \
    --max-batch-tokens 1024
```

### CUDA 内存不足

```bash
# 使用 CPU
minillm serve --model /path/to/model --device cpu
```

## 生产部署建议

1. **使用反向代理**: 在 Nginx/Caddy 后面运行
2. **限制请求速率**: 使用 API 网关或中间件
3. **启用日志**: 配置日志级别和输出
4. **监控资源**: 监控 CPU/GPU/内存使用情况
5. **负载均衡**: 多实例部署，使用负载均衡器

## 兼容性

miniLLM API 与 OpenAI API 兼容，支持：
- ✅ Chat Completions API
- ✅ Completions API
- ✅ Models API
- ✅ 流式输出 (SSE)
- ⏸️ Function calling (计划中)
- ⏸️ Embeddings (计划中)
