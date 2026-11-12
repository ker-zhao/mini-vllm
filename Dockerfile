# Dockerfile for Mini-VLLM Inference Server
#
# NOTE: Docker 部署当前「未维护、暂不可用」（见 docs/guide.md 的 Deployment 章节）：
# 基础镜像与构建流程有改动但未完成完整的构建验证。
#
# 基础镜像选择：项目要求 Python >= 3.12（pyproject.toml），而 Ubuntu 22.04 的
# 软件源只有 Python 3.10，所以这里使用自带 Python 3.12 的 Ubuntu 24.04 CUDA
# runtime 镜像。

FROM nvidia/cuda:12.6.3-runtime-ubuntu24.04

# 设置工作目录
WORKDIR /app

# 系统依赖：Python 3.12（Ubuntu 24.04 自带）与 curl（供 HEALTHCHECK 使用）
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-venv \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Ubuntu 24.04 的系统 pip 受 PEP 668（externally managed）限制，
# 依赖统一安装到独立 venv 里
ENV VIRTUAL_ENV=/opt/venv
RUN python3 -m venv "$VIRTUAL_ENV"
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

# 复制项目文件（.dockerignore 已排除 .venv/.git/缓存等）
COPY . /app

# 安装 Python 依赖
RUN pip install --no-cache-dir -e ".[server]"

# 暴露端口
EXPOSE 8000

# 设置环境变量
ENV PYTHONUNBUFFERED=1
ENV CUDA_VISIBLE_DEVICES=0

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

# 启动命令
ENTRYPOINT ["mini-vllm", "serve"]
CMD ["--host", "0.0.0.0", "--port", "8000"]
