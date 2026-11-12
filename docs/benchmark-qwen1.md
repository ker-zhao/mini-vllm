# Qwen-1.8B 离线吞吐对比

此基准对比 Mini-VLLM 与**仍支持 `QWenLMHeadModel` 的 vLLM 旧版**。本基准不测试 HTTP、模型加载耗时、TTFT 或内核单次延迟。

## 指标与负载

`benchmarks/compare_offline.py` 使用种子 0 生成**日常默认 16 条请求**；每条 prompt token 数和最大输出 token 数分别在 128–512 之间均匀抽样。两边各重复三轮，目标是在本机约 3 分钟内完成两边快速对比。旧版 256 请求、长度 100–1024 的负载约有 140084 个目标输出 token，已因耗时超过 10 分钟而停止；仅作为手动选择的长时压力场景，不再作为默认值。一次性提交全部请求给引擎，由各自的调度器决定执行批次。两个引擎**分别运行于独立 Python 进程**，读取同一份 JSON。token ID 随机采样自 `[0, 10000]`，不模拟自然语言语料。默认贪心采样、忽略 EOS、fp16，模型最长上下文 2048，最大并发序列数 8、每步最大批量 token 数 2048。预热单请求输出 1 token；每次正式运行在预热之后，不含模型加载与预热。每次运行前后同步 CUDA，以 `perf_counter` 测量批量生成耗时。

`输出吞吐 = 实际生成的输出 token 总数 / 批量生成耗时`。脚本同时核对每条输出是否生成满预设长度；若不满足则失败，不将目标长度冒充实际输出。重复三次，保留各次结果并计算输出吞吐中位数。结果 JSON 带有负载文件的 SHA-256，比较前须确认两侧哈希一致。无吞吐数字时应报告失败，不能据单侧结果推断速度差异。

公平性边界：相同模型权重、输入 token ID、输出长度、fp16、EOS 策略、贪心采样与调度容量；vLLM 使用自身的 KV 容量管理，Mini-VLLM 使用固定块数，二者 KV 内存分配不完全相同。vLLM 使用 `enforce_eager=True` 禁用 CUDA Graph（Mini-VLLM 无对应机制），并关闭前缀缓存；其余内部内核和调度算法不强行统一。两边顺序运行，不能同时驻留 GPU。

## 运行

需要 NVIDIA GPU、本地 Qwen-1.8B 权重，以及两个独立环境。Mini-VLLM 使用本项目 `.venv`；vLLM 需使用 **v0.23.0**（本地较新的 v0.30 开发版已移除 Qwen 一代架构），可创建独立环境，例如：

```bash
uv venv ~/.cache/mini-vllm-benchmark-vllm-0.23 --python 3.12
uv pip install --python ~/.cache/mini-vllm-benchmark-vllm-0.23/bin/python 'vllm==0.23.0'
```

安装成功**不等于**模型能在 GPU 上运行；先完成双方小负载校验，再跑正式负载。如下命令在项目根目录执行，设置你本地的模型路径，结果文件写到临时目录（不会提交模型权重）：

```bash
MODEL=/path/to/Qwen-1_8B/snapshot
MINI=.venv/bin/python
VLLM=~/.cache/mini-vllm-benchmark-vllm-0.23/bin/python
$MINI benchmarks/compare_offline.py --create --workload /tmp/qwen-smoke.json --count 2 --min-length 8 --max-length 12
$MINI benchmarks/compare_offline.py --engine minivllm --model "$MODEL" --workload /tmp/qwen-smoke.json --repeats 1 --output /tmp/mini-smoke.json
$VLLM benchmarks/compare_offline.py --engine vllm --model "$MODEL" --workload /tmp/qwen-smoke.json --repeats 1 --output /tmp/vllm-smoke.json
$MINI benchmarks/compare_offline.py --create --workload /tmp/qwen-quick.json
$MINI benchmarks/compare_offline.py --engine minivllm --model "$MODEL" --workload /tmp/qwen-quick.json --output /tmp/mini-quick.json
$VLLM benchmarks/compare_offline.py --engine vllm --model "$MODEL" --workload /tmp/qwen-quick.json --output /tmp/vllm-quick.json
```

可用 `--count`、`--min-length`、`--max-length`、`--seed` 调整负载；需要旧版长测时显式传入 `--count 256 --min-length 100 --max-length 1024`，并预留远超 3 分钟的时间。`--max-num-seqs` 和 `--max-num-batched-tokens` 应在两侧保持一致。`--num-gpu-blocks` 仅控制 Mini-VLLM 的 KV 块数，`--gpu-memory-utilization` 仅控制 vLLM 的显存预算。改变参数时请重新生成负载、在两侧使用相同参数，并单独标记不同实验，不得与默认结果混用。脚本每轮结束后向 stderr 输出耗时；完整报告在三轮结束后写入 JSON，异常中断时不会得到完整报告。

## 本机实测记录

截至 2026-11-11，本机为 RTX 4060 Ti 16 GB（检查时驱动 617.14），Mini-VLLM 源码提交 `bcd996f`，本项目环境为 Python 3.12.13、PyTorch 2.13.0+cu130、Transformers 5.16.1、Triton 3.7.1。vLLM 独立环境为 v0.23.0、PyTorch 2.11.0+cu130、Transformers 4.57.6。两侧使用同一份 16 请求负载，SHA-256 为 `252541ca5c9fb14c4869606137ef662e94f05ed6c62d20bb0345a67214f59f0d`；输入 5219、每轮实际输出 4804 tokens，最长单条上下文 918 tokens。每轮均按 `max_tokens` 完成。

| 引擎 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 输出吞吐中位数 | 命令墙钟时间 |
|---|---:|---:|---:|---:|---:|
| Mini-VLLM 0.1.0 | 23.600 s / 203.56 tok/s | 19.130 s / 251.13 tok/s | 19.040 s / 252.31 tok/s | **251.13 tok/s** | 77.33 s |
| vLLM 0.23.0 | 10.815 s / 444.21 tok/s | 10.842 s / 443.10 tok/s | 10.873 s / 441.84 tok/s | **443.10 tok/s** | 58.39 s |

本次相同负载下 vLLM 的吞吐中位数约为 Mini-VLLM 的 **1.76 倍**。两条命令串行运行的墙钟时间相加为 **135.72 秒（约 2 分 16 秒）**，包含各自启动、模型加载、预热和三轮生成；不包括负载生成及两条命令之间的人工操作时间。这是本机一次实测，并非每次均低于 3 分钟的保证。Mini-VLLM 首轮 23.60 秒高于后两轮约 19.1 秒，报告保留首轮而非剔除。原 256 请求 × 三轮测试超过 10 分钟未完成，已中止；不存在那份长负载的完整报告。

**功能验证**：正式测量前，Mini-VLLM 已用同一权重完成 2 请求（输入 20、输出 20 tokens，0.6183 秒）和 8 请求（输入 671、输出 646 tokens，3.0310 秒）的单次生成；vLLM 在同一 GPU 上分别完成相同 2 请求（0.2905 秒）和 8 请求（1.2074 秒）。这些短负载耗时不并入上表。

**环境说明**：本机 vLLM 开发版 0.30 已移除 `QWenLMHeadModel` 架构。v0.23.0 通过本机 7892 代理安装至仓库外的独立环境，未修改现有 vLLM 开发环境。WSL 下 vLLM 提示 `pin_memory=False`，其异步调度及 chunked prefill 保持默认开启。两侧不同的内核与依赖栈也会影响比较结果，勿将此单机实验外推到其他模型或硬件。
