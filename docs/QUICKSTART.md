# miniLLM 快速开始指南

## 安装

### 1. 克隆项目

```bash
git clone https://github.com/yourusername/miniLLM.git
cd miniLLM
```

### 2. 安装依赖

```bash
# 基础依赖
pip install -e .

# 服务器依赖 (HTTP API)
pip install -e ".[server]"

# 开发依赖 (可选)
pip install -e ".[dev]"
```

## 启动服务

### 基本用法

```bash
minillm serve --model /path/to/model
```

### 完整示例

```bash
# Qwen 模型示例
minillm serve \
    --model ~/.cache/huggingface/hub/models--Qwen--Qwen-1_8B/snapshots/xxx \
    --host 0.0.0.0 \
    --port 8000 \
    --device cuda \
    --max-concurrent 8
```

### 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model` | (必需) | 模型路径 |
| `--host` | 0.0.0.0 | 监听地址 |
| `--port` | 8000 | 监听端口 |
| `--device` | cuda | 运行设备 (cuda/cpu) |
| `--max-concurrent` | 8 | 最大并发请求数 |
| `--max-model-len` | 2048 | 最大模型长度 |
| `--max-batch-tokens` | 2048 | 最大批次 token 数 |
| `--scheduling-policy` | fcfs | 调度策略 (fcfs/priority) |

## 使用 API

### 方式 1: 使用 OpenAI SDK

```bash
pip install openai
```

```python
import openai

client = openai.OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="dummy"
)

# 非流式
response = client.chat.completions.create(
    model="qwen",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "你好！"}
    ],
    max_tokens=100,
    temperature=0.7
)

print(response.choices[0].message.content)

# 流式
stream = client.chat.completions.create(
    model="qwen",
    messages=[{"role": "user", "content": "讲个故事"}],
    stream=True,
    max_tokens=200
)

for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

### 方式 2: 使用 curl

```bash
# Chat Completions
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen",
    "messages": [
      {"role": "user", "content": "你好"}
    ],
    "max_tokens": 100
  }'

# Completions
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen",
    "prompt": "从前有座山",
    "max_tokens": 100
  }'
```

### 方式 3: 运行示例代码

```bash
# 交互式聊天
python examples/simple_client.py

# 批量测试
python examples/simple_client.py batch

# 完整测试
python examples/test_server.py
```

## API 端点

| 端点 | 方法 | 说明 |
|------|------|------|
| `/v1/chat/completions` | POST | Chat API (推荐) |
| `/v1/completions` | POST | 补全 API |
| `/v1/models` | GET | 模型列表 |
| `/health` | GET | 健康检查 |
| `/stats` | GET | 统计信息 |
| `/docs` | GET | API 文档 (Swagger UI) |

## 验证安装

### 1. 检查服务状态

```bash
curl http://localhost:8000/health
```

预期输出：
```json
{
  "status": "healthy",
  "model": "qwen-1.8B",
  "device": "cuda"
}
```

### 2. 测试生成

```bash
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen",
    "prompt": "Hello",
    "max_tokens": 10
  }'
```

### 3. 查看文档

访问: http://localhost:8000/docs

## 常见问题

### Q1: 找不到 minillm 命令

**A**: 确保已安装并激活虚拟环境：
```bash
pip install -e ".[server]"
# 或直接运行
python -m minillm.cli.main serve --model /path/to/model
```

### Q2: 缺少依赖

**A**: 安装服务器依赖：
```bash
pip install fastapi uvicorn pydantic pyyaml sse-starlette
```

### Q3: 端口被占用

**A**: 使用其他端口：
```bash
minillm serve --model /path/to/model --port 8001
```

### Q4: CUDA 内存不足

**A**: 降低并发数或使用 CPU：
```bash
# 降低并发
minillm serve --model /path/to/model --max-concurrent 4

# 使用 CPU
minillm serve --model /path/to/model --device cpu
```

### Q5: 模型加载失败

**A**: 检查模型路径和格式：
```bash
ls -la /path/to/model/
# 应该包含 config.json 和权重文件 (*.safetensors 或 *.bin)
```

## 性能调优

### 增加吞吐量

```bash
minillm serve \
    --model /path/to/model \
    --max-concurrent 16 \
    --max-batch-tokens 4096
```

### 降低延迟

```bash
minillm serve \
    --model /path/to/model \
    --max-concurrent 4 \
    --max-batch-tokens 1024
```

### 多 GPU (计划中)

```bash
# 将在未来版本支持
minillm serve \
    --model /path/to/model \
    --tensor-parallel-size 2
```

## 下一步

- 📖 阅读 [API 使用指南](API_GUIDE.md)
- 🚀 查看 [部署指南](DEPLOYMENT.md)
- 🧪 运行测试: `pytest tests/test_server_integration.py`
- 💡 探索示例: `examples/` 目录

## 获取帮助

```bash
# 查看帮助
minillm --help
minillm serve --help

# 查看日志
minillm serve --model /path/to/model --verbose
```

## 贡献

欢迎提交 Issue 和 Pull Request！
