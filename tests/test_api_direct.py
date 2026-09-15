"""
API 一致性测试：直接测试 FastAPI 路由，无需启动服务器进程

使用 FastAPI TestClient 直接调用路由，避免进程通信问题
"""

import json
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from minillm import Engine, SchedulerConfig, load_model
from minillm.generation import GenerationRequest
from minillm.tokenizer import TokenizerWrapper

# 固定模型路径
MODEL_PATH = "/home/ker/.cache/huggingface/hub/models--Qwen--Qwen-1_8B/snapshots/fa6e214ccbbc6a55235c26ef406355b6bfdf5eed"

# Baseline 结果缓存文件
BASELINE_CACHE_FILE = "/tmp/minillm_baseline_cache.json"


@pytest.fixture(scope="module")
def baseline_results():
    """生成或加载 baseline 结果"""
    cache_path = Path(BASELINE_CACHE_FILE)
    if cache_path.exists():
        print("\n✓ 从缓存加载 baseline 结果")
        with cache_path.open() as f:
            return json.load(f)

    print("\n生成 Baseline 结果...")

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
    ]

    baseline_results = {}

    for case in test_cases:
        print(f"  生成: {case['name']}")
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

        baseline_results[case["name"]] = {
            "prompt": case["prompt"],
            "max_tokens": case["max_tokens"],
            "temperature": case["temperature"],
            "generated_tokens": generated_tokens,
            "generated_text": generated_text,
            "num_tokens": len(generated_tokens),
        }

    # 保存
    cache_path = Path(BASELINE_CACHE_FILE)
    with cache_path.open("w") as f:
        json.dump(baseline_results, f, indent=2, ensure_ascii=False)

    # 清理
    del engine
    del model
    torch.cuda.empty_cache()

    print("✓ Baseline 生成完成\n")
    return baseline_results


@pytest.fixture(scope="module")
def test_client():
    """创建 FastAPI TestClient"""
    from minillm.server.app import create_app

    print("\n初始化 FastAPI 应用...")

    # 创建应用
    app = create_app(
        model_path=MODEL_PATH,
        device="cuda",
        max_concurrent=4,
        max_model_len=2048,
    )

    # 创建测试客户端
    client = TestClient(app)

    print("✓ FastAPI 应用初始化完成\n")

    yield client

    # 清理
    print("\n清理资源...")


class TestAPIConsistency:
    """API 一致性测试"""

    def test_health_check(self, test_client):
        """测试健康检查"""
        print(f"\n{'='*60}")
        print("测试: 健康检查")
        print(f"{'='*60}\n")

        response = test_client.get("/health")
        assert response.status_code == 200

        health = response.json()
        print(f"健康状态: {health}")
        assert health["status"] == "healthy"
        assert "model" in health
        assert "device" in health

        print("✓ 健康检查通过\n")

    def test_models_list(self, test_client):
        """测试模型列表"""
        print(f"\n{'='*60}")
        print("测试: 模型列表")
        print(f"{'='*60}\n")

        response = test_client.get("/v1/models")
        assert response.status_code == 200

        models = response.json()
        assert "data" in models
        assert len(models["data"]) > 0

        print(f"模型: {models['data'][0]['id']}")
        print("✓ 模型列表正常\n")

    def test_greedy_generation_short(self, baseline_results, test_client):
        """测试短文本的 greedy generation 一致性"""
        case_name = "short_greedy"
        baseline = baseline_results[case_name]

        print(f"\n{'='*60}")
        print(f"测试: {case_name} - API vs Engine 一致性")
        print(f"{'='*60}\n")

        print(f"Prompt: '{baseline['prompt']}'")
        print(f"参数: max_tokens={baseline['max_tokens']}, temperature={baseline['temperature']}")

        # 通过 API 生成
        response = test_client.post(
            "/v1/completions",
            json={
                "model": "qwen",
                "prompt": baseline["prompt"],
                "max_tokens": baseline["max_tokens"],
                "temperature": baseline["temperature"],
            },
        )

        assert response.status_code == 200
        result = response.json()

        api_text = result["choices"][0]["text"]
        api_tokens = result["usage"]["completion_tokens"]
        finish_reason = result["choices"][0]["finish_reason"]

        # 对比结果
        print("\n[Baseline Engine]")
        print(f"  Tokens: {baseline['num_tokens']}")
        print(f"  文本: {baseline['generated_text'][:80]}...")

        print("\n[API Response]")
        print(f"  Tokens: {api_tokens}")
        print(f"  文本: {api_text[:80]}...")
        print(f"  Finish reason: {finish_reason}")

        # 验证一致性
        token_diff = abs(baseline["num_tokens"] - api_tokens)
        token_diff_pct = (
            (token_diff / baseline["num_tokens"] * 100) if baseline["num_tokens"] > 0 else 0
        )

        print("\n[一致性检查]")
        print(f"  Token 数量差异: {token_diff} ({token_diff_pct:.1f}%)")

        # 由于是 greedy decoding，应该高度一致
        # 允许少量差异（可能是格式化或停止条件的微小差异）
        assert token_diff <= 2, f"Token 数量差异过大: {token_diff}"

        print("  ✓ 一致性测试通过\n")

    def test_greedy_generation_longer(self, baseline_results, test_client):
        """测试较长文本的一致性"""
        case_name = "longer_greedy"
        baseline = baseline_results[case_name]

        print(f"\n{'='*60}")
        print(f"测试: {case_name} - 较长文本一致性")
        print(f"{'='*60}\n")

        response = test_client.post(
            "/v1/completions",
            json={
                "model": "qwen",
                "prompt": baseline["prompt"],
                "max_tokens": baseline["max_tokens"],
                "temperature": baseline["temperature"],
            },
        )

        assert response.status_code == 200
        result = response.json()

        api_tokens = result["usage"]["completion_tokens"]
        api_text = result["choices"][0]["text"]

        print(f"[Baseline] {baseline['num_tokens']} tokens: {baseline['generated_text'][:60]}...")
        print(f"[API]      {api_tokens} tokens: {api_text[:60]}...")

        token_diff = abs(baseline["num_tokens"] - api_tokens)
        print(f"\nToken 数量差异: {token_diff}")

        assert token_diff <= 3, f"Token 数量差异过大: {token_diff}"
        print("✓ 较长文本一致性通过\n")

    def test_chat_completion(self, test_client):
        """测试 Chat Completion API"""
        print(f"\n{'='*60}")
        print("测试: Chat Completion API")
        print(f"{'='*60}\n")

        response = test_client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen",
                "messages": [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": "Say hello in one word."},
                ],
                "max_tokens": 10,
                "temperature": 0.0,
            },
        )

        assert response.status_code == 200
        result = response.json()

        content = result["choices"][0]["message"]["content"]
        tokens = result["usage"]["completion_tokens"]

        print("输入: Say hello in one word")
        print(f"输出: {content}")
        print(f"Tokens: {tokens}")

        assert content is not None
        assert len(content) > 0
        assert tokens > 0

        print("✓ Chat API 正常工作\n")

    def test_streaming_completion(self, test_client):
        """测试流式 Completion"""
        print(f"\n{'='*60}")
        print("测试: 流式 Completion")
        print(f"{'='*60}\n")

        response = test_client.post(
            "/v1/completions",
            json={
                "model": "qwen",
                "prompt": "Count from 1 to 5:",
                "max_tokens": 30,
                "temperature": 0.0,
                "stream": True,
            },
        )

        assert response.status_code == 200

        # TestClient 的流式响应处理
        content = response.content.decode("utf-8")
        lines = content.strip().split("\n")

        chunks = []
        for line in lines:
            if line.startswith("data: "):
                data = line[6:]  # 去掉 "data: " 前缀
                if data != "[DONE]":
                    chunks.append(data)

        print(f"收到 {len(chunks)} 个 chunks")

        # 流式响应应该有多个 chunks
        assert len(chunks) > 0, "流式响应应该包含至少一个 chunk"

        print("✓ 流式输出正常\n")

    def test_error_handling_invalid_max_tokens(self, test_client):
        """测试错误处理 - 无效的 max_tokens"""
        print(f"\n{'='*60}")
        print("测试: 错误处理 - 无效 max_tokens")
        print(f"{'='*60}\n")

        response = test_client.post(
            "/v1/completions",
            json={
                "model": "qwen",
                "prompt": "Hello",
                "max_tokens": 10000,  # 超过限制
            },
        )

        print(f"状态码: {response.status_code}")
        assert response.status_code in [400, 422]

        print("✓ 无效参数被正确拒绝\n")

    def test_error_handling_invalid_temperature(self, test_client):
        """测试错误处理 - 无效的 temperature"""
        print(f"\n{'='*60}")
        print("测试: 错误处理 - 无效 temperature")
        print(f"{'='*60}\n")

        response = test_client.post(
            "/v1/completions",
            json={
                "model": "qwen",
                "prompt": "Hello",
                "temperature": -1.0,  # 无效值
            },
        )

        print(f"状态码: {response.status_code}")
        assert response.status_code in [400, 422]

        print("✓ 无效参数被正确拒绝\n")

    def test_stats_endpoint(self, test_client):
        """测试统计信息端点"""
        print(f"\n{'='*60}")
        print("测试: 统计信息端点")
        print(f"{'='*60}\n")

        response = test_client.get("/stats")
        assert response.status_code == 200

        stats = response.json()
        assert "engine" in stats
        assert "service" in stats
        assert "total_requests" in stats["service"]

        print("统计信息:")
        print(f"  总请求: {stats['service']['total_requests']}")
        print(f"  总 tokens: {stats['service']['total_tokens_generated']}")

        print("✓ 统计信息正常\n")


if __name__ == "__main__":
    # 运行测试
    pytest.main([__file__, "-v", "-s", "--tb=short"])
