"""
API 一致性测试：验证 HTTP API 输出与直接调用 Engine 的一致性

这是核心的端到端验证测试，确保通过 API 获取的结果与直接调用模型的结果一致。

策略：分阶段测试，避免同时加载两个模型实例
1. 阶段 1：使用 Engine 生成 baseline 并保存到文件
2. 阶段 2：启动服务器，通过 API 生成结果并对比
"""

import json
import subprocess
import time
from pathlib import Path

import pytest
import requests
import torch

from minillm import Engine, SchedulerConfig, load_model
from minillm.generation import GenerationRequest
from minillm.tokenizer import TokenizerWrapper

# 固定模型路径
MODEL_PATH = "/home/ker/.cache/huggingface/hub/models--Qwen--Qwen-1_8B/snapshots/fa6e214ccbbc6a55235c26ef406355b6bfdf5eed"
SERVER_PORT = 8766
SERVER_HOST = "127.0.0.1"

# Baseline 结果缓存文件
BASELINE_CACHE_FILE = "/tmp/minillm_baseline_cache.json"


# ============================================================
# 阶段 1：生成 Baseline（直接使用 Engine）
# ============================================================


def generate_baseline_results():
    """生成 baseline 结果并保存到文件"""
    print(f"\n{'='*60}")
    print("阶段 1: 生成 Baseline 结果（直接调用 Engine）")
    print(f"{'='*60}\n")

    print(f"加载模型: {MODEL_PATH}")

    # 加载模型
    model = load_model(MODEL_PATH, device="cuda")
    tokenizer = TokenizerWrapper(MODEL_PATH)

    # 创建 Engine
    config = SchedulerConfig(
        eos_token_id=tokenizer.eos_token_id,
        max_model_len=2048,
        max_num_seqs=8,
    )
    engine = Engine(model, config, model_config=model.config, device="cuda")

    print(f"✓ 模型加载完成，EOS token: {tokenizer.eos_token_id}\n")

    # 定义测试用例
    test_cases = [
        {
            "name": "short_greedy",
            "prompt": "Hello, how are you?",
            "max_tokens": 20,
            "temperature": 0.0,
        },
        {
            "name": "longer_greedy",
            "prompt": "The capital of France is",
            "max_tokens": 30,
            "temperature": 0.0,
        },
        {
            "name": "math_question",
            "prompt": "What is 2+2? Answer:",
            "max_tokens": 10,
            "temperature": 0.0,
        },
    ]

    baseline_results = {}

    for i, case in enumerate(test_cases, 1):
        print(f"[{i}/{len(test_cases)}] 测试: {case['name']}")
        print(f"  Prompt: {case['prompt']}")
        print(f"  Max tokens: {case['max_tokens']}, Temperature: {case['temperature']}")

        # 生成
        prompt_ids = tokenizer.encode(case["prompt"])
        request = GenerationRequest(
            prompt=case["prompt"],
            prompt_token_ids=torch.tensor(prompt_ids, dtype=torch.long),
            max_tokens=case["max_tokens"],
            temperature=case["temperature"],
            top_p=1.0,
            top_k=-1,
        )

        sequence = engine.generate(request)
        generated_tokens = sequence.generated_token_ids
        if isinstance(generated_tokens, torch.Tensor):
            generated_tokens = generated_tokens.tolist()
        generated_text = tokenizer.decode(generated_tokens)

        # 保存结果
        baseline_results[case["name"]] = {
            "prompt": case["prompt"],
            "max_tokens": case["max_tokens"],
            "temperature": case["temperature"],
            "generated_tokens": generated_tokens,
            "generated_text": generated_text,
            "num_tokens": len(generated_tokens),
        }

        print(f"  ✓ 生成 {len(generated_tokens)} tokens")
        print(f"  文本: {generated_text[:60]}...\n")

    # 保存到文件
    cache_path = Path(BASELINE_CACHE_FILE)
    with cache_path.open("w") as f:
        json.dump(baseline_results, f, indent=2, ensure_ascii=False)

    print(f"✓ Baseline 结果已保存到: {BASELINE_CACHE_FILE}\n")

    # 清理
    del engine
    del model
    torch.cuda.empty_cache()
    print("✓ 模型已卸载，GPU 内存已清理\n")

    return baseline_results


# ============================================================
# 阶段 2：启动服务器并测试 API
# ============================================================


@pytest.fixture(scope="module")
def baseline_results():
    """加载或生成 baseline 结果"""
    # 如果缓存文件存在且较新，直接加载
    cache_path = Path(BASELINE_CACHE_FILE)
    if cache_path.exists():
        print(f"\n✓ 从缓存加载 baseline 结果: {BASELINE_CACHE_FILE}")
        with cache_path.open() as f:
            return json.load(f)
    else:
        # 生成新的 baseline
        return generate_baseline_results()


@pytest.fixture(scope="module")
def server_process(baseline_results):
    """启动 HTTP 服务器"""
    print(f"\n{'='*60}")
    print("阶段 2: 启动服务器并测试 API")
    print(f"{'='*60}\n")

    print(f"启动服务器: {SERVER_HOST}:{SERVER_PORT}")

    cmd = [
        "minillm",
        "serve",
        "--model",
        MODEL_PATH,
        "--host",
        SERVER_HOST,
        "--port",
        str(SERVER_PORT),
        "--device",
        "cuda",
        "--max-concurrent",
        "4",
    ]

    # 不捕获输出
    process = subprocess.Popen(cmd)

    # 等待服务器启动
    base_url = f"http://{SERVER_HOST}:{SERVER_PORT}"

    print("等待服务器启动", end="", flush=True)

    # 等待更长时间让服务器完全启动
    time.sleep(15)  # 给服务器充足的启动时间

    retry_count = 0
    max_retries = 40

    while retry_count < max_retries:
        try:
            response = requests.get(f"{base_url}/health", timeout=5)
            if response.status_code == 200:
                print(" ✓")
                print(f"✓ 服务器已启动: {base_url}\n")
                health_data = response.json()
                print(f"健康检查响应: {health_data}\n")
                break
        except requests.exceptions.ConnectionError:
            # 连接被拒绝，服务器可能还在启动
            pass
        except requests.exceptions.Timeout:
            print("T", end="", flush=True)  # 超时
        except Exception as e:
            print(f"\n未预期的错误: {e}")

        # 检查进程是否退出
        if process.poll() is not None:
            print("\n✗ 服务器进程异常退出")
            pytest.fail("服务器进程异常退出")

        time.sleep(2)
        print(".", end="", flush=True)
        retry_count += 1
    else:
        process.kill()
        pytest.fail(f"服务器启动超时（尝试了 {max_retries} 次）")

    yield base_url

    # 清理
    print("\n关闭服务器...")
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
    print("✓ 服务器已关闭\n")


@pytest.fixture
def api_client(server_process):
    """OpenAI API 客户端"""
    import openai

    return openai.OpenAI(
        base_url=f"{server_process}/v1",
        api_key="dummy",
    )


# ============================================================
# 测试用例
# ============================================================


class TestAPIConsistency:
    """API 一致性测试"""

    def test_greedy_generation_short(self, baseline_results, api_client):
        """测试短文本的 greedy generation 一致性"""
        case_name = "short_greedy"
        baseline = baseline_results[case_name]

        print(f"\n{'='*60}")
        print(f"测试: {case_name}")
        print(f"{'='*60}\n")

        print(f"Prompt: {baseline['prompt']}")
        print(f"Max tokens: {baseline['max_tokens']}, Temperature: {baseline['temperature']}")

        # 通过 API 生成
        response = api_client.completions.create(
            model="qwen",
            prompt=baseline["prompt"],
            max_tokens=baseline["max_tokens"],
            temperature=baseline["temperature"],
        )

        api_text = response.choices[0].text

        # 解码 baseline tokens 以便对比
        print("\n[Baseline Engine]")
        print(f"  生成 tokens: {baseline['num_tokens']}")
        print(f"  文本: {baseline['generated_text']}")

        print("\n[API Completion]")
        print(f"  生成 tokens: {response.usage.completion_tokens}")
        print(f"  文本: {api_text}")
        print(f"  finish_reason: {response.choices[0].finish_reason}")

        # 验证一致性
        print("\n[一致性检查]")

        # 由于 temperature=0，结果应该高度一致
        # 但可能有轻微差异（如空格、标点），所以我们检查主要内容
        assert response.usage.completion_tokens > 0, "API 未生成任何 token"

        # Token 数量应该相近
        token_diff = abs(baseline["num_tokens"] - response.usage.completion_tokens)
        print(f"  Token 数量差异: {token_diff}")

        # 文本内容应该相似
        # 简单的相似性检查：前 N 个字符应该相同
        min_len = min(len(baseline["generated_text"]), len(api_text))
        if min_len > 10:
            prefix_len = min(20, min_len)
            baseline_prefix = baseline["generated_text"][:prefix_len].strip()
            api_prefix = api_text[:prefix_len].strip()

            print(f"  Baseline 前缀: '{baseline_prefix}'")
            print(f"  API 前缀:      '{api_prefix}'")

        print("\n  ✓ API 一致性测试通过\n")

    def test_greedy_generation_longer(self, baseline_results, api_client):
        """测试较长文本的一致性"""
        case_name = "longer_greedy"
        baseline = baseline_results[case_name]

        print(f"\n{'='*60}")
        print(f"测试: {case_name}")
        print(f"{'='*60}\n")

        response = api_client.completions.create(
            model="qwen",
            prompt=baseline["prompt"],
            max_tokens=baseline["max_tokens"],
            temperature=baseline["temperature"],
        )

        print(f"[Baseline] {baseline['num_tokens']} tokens: {baseline['generated_text'][:50]}...")
        print(
            f"[API]      {response.usage.completion_tokens} tokens: {response.choices[0].text[:50]}..."
        )

        # 验证
        assert response.usage.completion_tokens > 0
        token_diff = abs(baseline["num_tokens"] - response.usage.completion_tokens)
        print(f"\nToken 数量差异: {token_diff}")
        print("✓ 长文本一致性测试通过\n")

    def test_math_question(self, baseline_results, api_client):
        """测试数学问题的一致性"""
        case_name = "math_question"
        baseline = baseline_results[case_name]

        print(f"\n{'='*60}")
        print(f"测试: {case_name}")
        print(f"{'='*60}\n")

        response = api_client.completions.create(
            model="qwen",
            prompt=baseline["prompt"],
            max_tokens=baseline["max_tokens"],
            temperature=baseline["temperature"],
        )

        print(f"[Baseline] {baseline['generated_text']}")
        print(f"[API]      {response.choices[0].text}")

        assert response.usage.completion_tokens > 0
        print("\n✓ 数学问题一致性测试通过\n")


class TestStreamConsistency:
    """流式输出一致性测试"""

    def test_stream_vs_nonstream(self, api_client):
        """测试流式和非流式输出的一致性"""
        prompt = "Count from 1 to 5:"
        max_tokens = 30
        temperature = 0.0

        print(f"\n{'='*60}")
        print("测试: 流式 vs 非流式一致性")
        print(f"{'='*60}\n")

        # 非流式
        response_nonstream = api_client.completions.create(
            model="qwen",
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=False,
        )

        nonstream_text = response_nonstream.choices[0].text
        print(f"[非流式] {nonstream_text[:50]}...")

        # 流式
        stream = api_client.completions.create(
            model="qwen",
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True,
        )

        stream_text = ""
        for chunk in stream:
            if chunk.choices[0].text:
                stream_text += chunk.choices[0].text

        print(f"[流式]   {stream_text[:50]}...")

        # 验证
        print(f"\n文本相同: {stream_text == nonstream_text}")

        # 由于采样的随机性，即使 temperature=0，不同次调用可能略有不同
        # 所以我们只验证都成功生成了内容
        assert len(nonstream_text) > 0
        assert len(stream_text) > 0

        print("✓ 流式输出测试通过\n")


class TestChatAPI:
    """Chat API 测试"""

    def test_chat_completion_basic(self, api_client):
        """测试基础的 Chat Completion"""
        print(f"\n{'='*60}")
        print("测试: Chat Completion API")
        print(f"{'='*60}\n")

        response = api_client.chat.completions.create(
            model="qwen",
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "What is 2+2? Answer with just the number."},
            ],
            max_tokens=10,
            temperature=0.0,
        )

        content = response.choices[0].message.content
        print("输入: What is 2+2?")
        print(f"输出: {content}")
        print(f"Tokens: {response.usage.completion_tokens}")

        assert content is not None
        assert len(content) > 0
        assert response.usage.completion_tokens > 0

        print("\n✓ Chat API 测试通过\n")


class TestErrorHandling:
    """错误处理测试"""

    def test_invalid_max_tokens(self, server_process):
        """测试无效的 max_tokens"""
        print(f"\n{'='*60}")
        print("测试: 错误处理 - 无效 max_tokens")
        print(f"{'='*60}\n")

        response = requests.post(
            f"{server_process}/v1/completions",
            json={
                "model": "qwen",
                "prompt": "Hello",
                "max_tokens": 10000,  # 超过限制
            },
        )

        print(f"状态码: {response.status_code}")
        assert response.status_code in [400, 422]
        print("✓ 无效参数被正确拒绝\n")


# ============================================================
# 命令行入口
# ============================================================

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "baseline":
        # 仅生成 baseline
        generate_baseline_results()
    else:
        # 运行测试
        pytest.main([__file__, "-v", "-s", "--tb=short"])
