#!/usr/bin/env bash
# 验证 TP=2 服务的优雅退出：向 torchrun 发 SIGTERM，检查所有 rank 是否干净退出。
#
# 用法: scripts/check_tp_shutdown.sh <model_path> [port]
set -uo pipefail

MODEL="${1:?需要模型路径}"
PORT="${2:-8125}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG=/tmp/tp_shutdown_check.log

cd "$REPO_ROOT"
rm -f "$LOG"

setsid python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 \
  -m minillm.cli.main serve --model "$MODEL" \
  --tp-size 2 --device cuda:0 --tp-backend gloo \
  --host 127.0.0.1 --port "$PORT" --max-concurrent 4 >"$LOG" 2>&1 &
TORCHRUN_SHELL=$!

# 等待就绪
for _ in $(seq 1 60); do
  if curl -s -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    echo "服务已就绪"
    break
  fi
  sleep 5
done

echo "=== 发一个请求确认可用 ==="
curl -s -m 90 "http://127.0.0.1:$PORT/v1/completions" -H 'Content-Type: application/json' \
  -d '{"model":"qwen","prompt":"2+2=","max_tokens":4,"temperature":0}' \
  | head -c 200
echo

TORCHRUN_PID=$(pgrep -f "torch.distributed.run.*--nproc-per-node=2" | head -1)
echo "=== 向 torchrun($TORCHRUN_PID) 发 SIGTERM ==="
kill -TERM "$TORCHRUN_PID"

for i in $(seq 1 30); do
  if ! kill -0 "$TORCHRUN_PID" 2>/dev/null; then
    echo "torchrun 在 ${i}0s 内退出"
    break
  fi
  sleep 1
done

sleep 5
REMAINING=$(pgrep -f "minillm.cli.main serve" | wc -l)
echo "=== 残留 worker 进程数: $REMAINING ==="

echo "=== 退出相关日志 ==="
grep -nE "Shutting down|shut down|Background thread exited|pair closure|连接|Traceback|ERROR|Uvicorn running" "$LOG" | tail -25
echo "=== 日志行数: $(wc -l < "$LOG") ==="
