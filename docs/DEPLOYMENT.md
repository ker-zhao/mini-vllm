# miniLLM 部署指南

## Docker 部署

### 1. 构建镜像

```bash
docker build -t minillm:latest .
```

### 2. 运行容器

```bash
# CPU 版本
docker run -d \
  --name minillm \
  -p 8000:8000 \
  -v /path/to/model:/models \
  minillm:latest \
  --model /models \
  --device cpu

# GPU 版本 (需要 nvidia-docker)
docker run -d \
  --name minillm \
  --gpus all \
  -p 8000:8000 \
  -v /path/to/model:/models \
  minillm:latest \
  --model /models \
  --device cuda
```

## Systemd 服务

### 1. 创建服务文件

```bash
sudo vim /etc/systemd/system/minillm.service
```

内容：
```ini
[Unit]
Description=miniLLM Inference Server
After=network.target

[Service]
Type=simple
User=your-user
WorkingDirectory=/path/to/miniLLM
Environment="PATH=/path/to/venv/bin"
ExecStart=/path/to/venv/bin/minillm serve --model /path/to/model --host 0.0.0.0 --port 8000
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

### 2. 启动服务

```bash
# 重载配置
sudo systemctl daemon-reload

# 启动服务
sudo systemctl start minillm

# 开机自启
sudo systemctl enable minillm

# 查看状态
sudo systemctl status minillm

# 查看日志
sudo journalctl -u minillm -f
```

## Nginx 反向代理

### 配置示例

```nginx
upstream minillm {
    server 127.0.0.1:8000;
}

server {
    listen 80;
    server_name your-domain.com;

    # 限流
    limit_req_zone $binary_remote_addr zone=minillm_limit:10m rate=10r/s;
    limit_req zone=minillm_limit burst=20 nodelay;

    location / {
        proxy_pass http://minillm;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # 流式响应需要禁用缓冲
        proxy_buffering off;
        proxy_cache off;

        # 超时设置
        proxy_connect_timeout 60s;
        proxy_send_timeout 300s;
        proxy_read_timeout 300s;
    }
}
```

## 负载均衡

### 多实例部署

```bash
# 启动多个实例，监听不同端口
minillm serve --model /path/to/model --port 8001 &
minillm serve --model /path/to/model --port 8002 &
minillm serve --model /path/to/model --port 8003 &
```

### Nginx 负载均衡配置

```nginx
upstream minillm_cluster {
    least_conn;  # 最少连接
    server 127.0.0.1:8001;
    server 127.0.0.1:8002;
    server 127.0.0.1:8003;
}

server {
    listen 80;
    server_name your-domain.com;

    location / {
        proxy_pass http://minillm_cluster;
        # ... 其他配置同上
    }
}
```

## 性能优化建议

### 1. 硬件配置

**最低配置:**
- CPU: 4 核
- 内存: 16GB
- GPU: NVIDIA GPU with 8GB+ VRAM (可选)

**推荐配置:**
- CPU: 8+ 核
- 内存: 32GB+
- GPU: NVIDIA A100/A10/V100

### 2. 参数调优

```bash
# 增加并发数（适用于短文本）
minillm serve --model /path/to/model --max-concurrent 16

# 增加批次大小（适用于长文本）
minillm serve --model /path/to/model --max-batch-tokens 4096

# 使用优先级调度（多租户场景）
minillm serve --model /path/to/model --scheduling-policy priority
```

### 3. 系统调优

```bash
# 增加文件描述符限制
ulimit -n 65536

# 禁用 swap（避免内存交换影响性能）
sudo swapoff -a

# CUDA 优化
export CUDA_LAUNCH_BLOCKING=0
export CUDA_DEVICE_ORDER=PCI_BUS_ID
```

## 监控和日志

### 健康检查

```bash
# 添加到监控系统（如 Prometheus）
curl http://localhost:8000/health

# 获取统计信息
curl http://localhost:8000/stats
```

### 日志配置

```bash
# 启用详细日志
minillm serve --model /path/to/model --verbose

# 重定向日志到文件
minillm serve --model /path/to/model > /var/log/minillm.log 2>&1
```

## 安全建议

1. **API 认证**: 在反向代理层添加认证
2. **速率限制**: 使用 Nginx 或 API 网关限流
3. **HTTPS**: 使用 SSL/TLS 加密传输
4. **防火墙**: 限制访问 IP
5. **日志审计**: 记录所有 API 请求

## 故障排除

### 问题 1: 服务无法启动

```bash
# 检查端口占用
netstat -tlnp | grep 8000

# 检查模型路径
ls -la /path/to/model

# 检查 CUDA
nvidia-smi
```

### 问题 2: 内存不足

```bash
# 减少并发数
minillm serve --model /path/to/model --max-concurrent 4

# 减少批次大小
minillm serve --model /path/to/model --max-batch-tokens 1024

# 使用 CPU
minillm serve --model /path/to/model --device cpu
```

### 问题 3: 响应慢

```bash
# 检查 GPU 使用率
nvidia-smi -l 1

# 检查网络
curl -w "@curl-format.txt" -o /dev/null -s http://localhost:8000/health

# 增加 worker 数（不推荐，会增加显存占用）
# miniLLM 使用单进程模型，通过 continuous batching 实现并发
```

## 升级和回滚

### 升级步骤

```bash
# 1. 备份配置
cp /etc/systemd/system/minillm.service /etc/systemd/system/minillm.service.bak

# 2. 停止服务
sudo systemctl stop minillm

# 3. 更新代码
cd /path/to/miniLLM
git pull
pip install -e ".[server]"

# 4. 启动服务
sudo systemctl start minillm

# 5. 验证
curl http://localhost:8000/health
```

### 回滚步骤

```bash
# 1. 停止服务
sudo systemctl stop minillm

# 2. 回滚代码
git checkout <previous-version>
pip install -e ".[server]"

# 3. 恢复配置
cp /etc/systemd/system/minillm.service.bak /etc/systemd/system/minillm.service

# 4. 启动服务
sudo systemctl start minillm
```
