#!/bin/bash

# Mini-vLLM 服务器启动脚本示例

# 设置变量
MODEL_PATH="${MODEL_PATH:-/path/to/model}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
DEVICE="${DEVICE:-cuda}"
MAX_CONCURRENT="${MAX_CONCURRENT:-8}"

# 颜色输出
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${GREEN}======================================${NC}"
echo -e "${GREEN}  Mini-vLLM 服务器启动${NC}"
echo -e "${GREEN}======================================${NC}"
echo ""
echo -e "${YELLOW}配置:${NC}"
echo -e "  模型路径: ${MODEL_PATH}"
echo -e "  监听地址: ${HOST}:${PORT}"
echo -e "  运行设备: ${DEVICE}"
echo -e "  最大并发: ${MAX_CONCURRENT}"
echo ""

# 检查模型路径
if [ ! -d "$MODEL_PATH" ]; then
    echo -e "${RED}错误: 模型路径不存在: ${MODEL_PATH}${NC}"
    echo -e "${YELLOW}请设置正确的模型路径:${NC}"
    echo -e "  export MODEL_PATH=/path/to/your/model"
    exit 1
fi

# 检查是否安装了依赖
if ! python -c "import fastapi" 2>/dev/null; then
    echo -e "${RED}错误: 未安装服务器依赖${NC}"
    echo -e "${YELLOW}请运行:${NC}"
    echo -e "  uv pip install -e \".[server]\""
    exit 1
fi

# 启动服务器
echo -e "${GREEN}启动服务器...${NC}"
echo ""

mini-vllm serve \
    --model "$MODEL_PATH" \
    --host "$HOST" \
    --port "$PORT" \
    --device "$DEVICE" \
    --max-concurrent "$MAX_CONCURRENT"
