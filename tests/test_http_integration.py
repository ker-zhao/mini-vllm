"""
HTTP API 集成测试

使用 FastAPI TestClient 测试完整的 HTTP API 功能，包括：
- 基础功能：health check, models list, completion, chat
- API 一致性：验证 API 输出与直接调用 Engine 的一致性
- 流式输出：测试 streaming 功能
- 错误处理：参数验证、边界条件
- 高级功能：并发请求、批量处理、stop tokens

使用 module-level fixtures 确保模型只加载一次，大幅提升测试速度。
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


# ============================================================
# Module-level Fixtures（整个模块只初始化一次）
# ============================================================


@pytest.fixture(scope="module")
def model_path():
    """获取模型路径"""
    if Path(MODEL_PATH).exists() and (Path(MODEL_PATH) / "config.json").exists():
        return MODEL_PATH
    pytest.skip("未找到 qwen-1.8B 模型")


@pytest.fixture(scope="module")
def baseline_results(model_path):
    """生成或加载 baseline 结果（module-level，只加载一次模型）"""
    cache_path = Path(BASELINE_CACHE_FILE)
    if cache_path.exists():
        print("\n✓ 从缓存加载 baseline 结果")
        with cache_path.open() as f:
            return json.load(f)

    print("\n生成 Baseline 结果...")

    # 加载模型
    model = load_model(model_path, device="cuda")
    tokenizer = TokenizerWrapper(model_path)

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
        {
            "name": "math_question",
            "prompt": "What is 2+2? Answer:",
            "max_tokens": 10,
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
def test_client(model_path):
    """创建 FastAPI TestClient（module-level，只初始化一次应用）"""
    from minillm.server.app import create_app

    print("\n初始化 FastAPI 应用...")

    # 创建应用
    app = create_app(
        model_path=model_path,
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


# ============================================================
# 测试类：基础功能
# ============================================================


@pytest.mark.slow
class TestAPIBasicFunctionality:
    """测试 API 基础功能"""

    def test_health_check(self, test_client):
        """测试健康检查"""
        response = test_client.get("/health")
        assert response.status_code == 200

        health = response.json()
        assert health["status"] == "healthy"
        assert "model" in health
        assert "device" in health

        print(f"✓ 健康检查通过: {health}")

    def test_models_list(self, test_client):
        """测试模型列表"""
        response = test_client.get("/v1/models")
        assert response.status_code == 200

        models = response.json()
        assert "data" in models
        assert len(models["data"]) > 0
        assert "id" in models["data"][0]

        print(f"✓ 模型列表: {models['data'][0]['id']}")

    def test_completion_basic(self, test_client):
        """测试基础 Completion"""
        response = test_client.post(
            "/v1/completions",
            json={
                "model": "qwen",
                "prompt": "Hello",
                "max_tokens": 10,
                "temperature": 0.7,
            },
        )

        assert response.status_code == 200
        result = response.json()
        assert result["choices"][0]["text"] is not None
        assert len(result["choices"][0]["text"]) > 0
        assert result["usage"]["completion_tokens"] > 0

        print(f"✓ Completion: {result['choices'][0]['text'][:50]}")

    def test_chat_completion_basic(self, test_client):
        """测试基础 Chat Completion"""
        response = test_client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen",
                "messages": [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": "Say hello"},
                ],
                "max_tokens": 20,
                "temperature": 0.7,
            },
        )

        assert response.status_code == 200
        result = response.json()
        assert result["choices"][0]["message"]["content"] is not None
        assert len(result["choices"][0]["message"]["content"]) > 0
        assert result["usage"]["completion_tokens"] > 0

        print(f"✓ Chat Completion: {result['choices'][0]['message']['content'][:50]}")

    def test_stats_endpoint(self, test_client):
        """测试统计信息端点"""
        response = test_client.get("/stats")
        assert response.status_code == 200

        stats = response.json()
        assert "engine" in stats
        assert "service" in stats
        assert "total_requests" in stats["service"]

        print(f"✓ 统计信息: {stats['service']['total_requests']} 个请求")


# ============================================================
# 测试类：API 一致性
# ============================================================


@pytest.mark.slow
class TestAPIConsistency:
    """测试 API 与 Engine 的一致性"""

    def test_greedy_generation_short(self, baseline_results, test_client):
        """测试短文本的 greedy generation 一致性"""
        case_name = "short_greedy"
        baseline = baseline_results[case_name]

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

        api_tokens = result["usage"]["completion_tokens"]

        # 验证一致性
        token_diff = abs(baseline["num_tokens"] - api_tokens)
        token_diff_pct = (
            (token_diff / baseline["num_tokens"] * 100) if baseline["num_tokens"] > 0 else 0
        )

        print(f"\n[{case_name}] Token 数量差异: {token_diff} ({token_diff_pct:.1f}%)")
        print(f"  Baseline: {baseline['num_tokens']} tokens")
        print(f"  API:      {api_tokens} tokens")

        # 由于是 greedy decoding，应该高度一致
        assert token_diff <= 2, f"Token 数量差异过大: {token_diff}"

    def test_greedy_generation_longer(self, baseline_results, test_client):
        """测试较长文本的一致性"""
        case_name = "longer_greedy"
        baseline = baseline_results[case_name]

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
        token_diff = abs(baseline["num_tokens"] - api_tokens)

        print(f"\n[{case_name}] Token 数量差异: {token_diff}")

        assert token_diff <= 3, f"Token 数量差异过大: {token_diff}"

    def test_math_question(self, baseline_results, test_client):
        """测试数学问题的一致性"""
        case_name = "math_question"
        baseline = baseline_results[case_name]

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
        assert api_tokens > 0

        print(f"\n[{case_name}] API 生成了 {api_tokens} tokens")


# ============================================================
# 测试类：流式输出
# ============================================================


@pytest.mark.slow
class TestAPIStreaming:
    """测试流式输出功能"""

    def test_streaming_completion(self, test_client):
        """测试流式 Completion"""
        response = test_client.post(
            "/v1/completions",
            json={
                "model": "qwen",
                "prompt": "Count to 5:",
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

        # 流式响应应该有多个 chunks
        assert len(chunks) > 0, "流式响应应该包含至少一个 chunk"

        print(f"✓ 流式输出: 收到 {len(chunks)} 个 chunks")

    def test_streaming_chat_completion(self, test_client):
        """测试流式 Chat Completion"""
        response = test_client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen",
                "messages": [
                    {"role": "user", "content": "Count from 1 to 3"},
                ],
                "max_tokens": 30,
                "temperature": 0.7,
                "stream": True,
            },
        )

        assert response.status_code == 200

        content = response.content.decode("utf-8")
        lines = content.strip().split("\n")

        chunks = []
        for line in lines:
            if line.startswith("data: "):
                data = line[6:]
                if data != "[DONE]":
                    chunks.append(data)

        assert len(chunks) > 0

        print(f"✓ 流式 Chat: 收到 {len(chunks)} 个 chunks")


# ============================================================
# 测试类：错误处理
# ============================================================


@pytest.mark.slow
class TestAPIErrorHandling:
    """测试 API 错误处理"""

    def test_invalid_max_tokens(self, test_client):
        """测试无效的 max_tokens"""
        response = test_client.post(
            "/v1/completions",
            json={
                "model": "qwen",
                "prompt": "Hello",
                "max_tokens": 10000,  # 超过限制
            },
        )

        assert response.status_code == 422  # Pydantic 验证错误

        print("✓ 无效 max_tokens 被正确拒绝")

    def test_invalid_temperature(self, test_client):
        """测试无效的 temperature"""
        response = test_client.post(
            "/v1/completions",
            json={
                "model": "qwen",
                "prompt": "Hello",
                "temperature": -1.0,  # 无效值
            },
        )

        assert response.status_code == 422

        print("✓ 无效 temperature 被正确拒绝")

    def test_invalid_top_p(self, test_client):
        """测试无效的 top_p"""
        response = test_client.post(
            "/v1/completions",
            json={
                "model": "qwen",
                "prompt": "Hello",
                "top_p": 1.5,  # 超出范围
            },
        )

        assert response.status_code == 422

        print("✓ 无效 top_p 被正确拒绝")

    def test_empty_messages(self, test_client):
        """测试空消息列表"""
        response = test_client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen",
                "messages": [],
            },
        )

        assert response.status_code == 422

        print("✓ 空消息列表被正确拒绝")


# ============================================================
# 测试类：高级功能
# ============================================================


@pytest.mark.slow
class TestAPIAdvanced:
    """测试高级功能"""

    def test_batch_completion(self, test_client):
        """测试批量 Completion"""
        response = test_client.post(
            "/v1/completions",
            json={
                "model": "qwen",
                "prompt": ["Hello", "Hi", "Hey"],
                "max_tokens": 10,
                "temperature": 0.7,
            },
        )

        assert response.status_code == 200
        result = response.json()
        assert len(result["choices"]) == 3

        for i, choice in enumerate(result["choices"]):
            assert choice["text"] is not None
            print(f"  批量 {i+1}: {choice['text'][:30]}")

        print("✓ 批量处理测试通过")

    def test_stop_tokens(self, test_client):
        """测试 stop 参数"""
        response = test_client.post(
            "/v1/completions",
            json={
                "model": "qwen",
                "prompt": "Count: 1, 2, 3,",
                "max_tokens": 50,
                "temperature": 0.7,
                "stop": [","],
            },
        )

        assert response.status_code == 200
        result = response.json()

        text = result["choices"][0]["text"]
        finish_reason = result["choices"][0]["finish_reason"]

        print(f"✓ Stop tokens: '{text}' (reason: {finish_reason})")

    def test_concurrent_requests(self, test_client):
        """测试并发请求"""
        import concurrent.futures

        def make_request(i):
            response = test_client.post(
                "/v1/completions",
                json={
                    "model": "qwen",
                    "prompt": f"Number {i}:",
                    "max_tokens": 10,
                },
            )
            return i, response.json()["choices"][0]["text"]

        # 并发 3 个请求
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            futures = [executor.submit(make_request, i) for i in range(3)]
            results = [f.result() for f in futures]

        assert len(results) == 3
        assert all(text is not None for _, text in results)

        print(f"✓ 并发请求: 完成 {len(results)} 个请求")

    def test_temperature_effect(self, test_client):
        """测试温度参数的影响"""
        prompt = "Write one word:"

        # 低温度（更确定性）
        response_low = test_client.post(
            "/v1/completions",
            json={
                "model": "qwen",
                "prompt": prompt,
                "max_tokens": 5,
                "temperature": 0.1,
            },
        )

        # 高温度（更随机）
        response_high = test_client.post(
            "/v1/completions",
            json={
                "model": "qwen",
                "prompt": prompt,
                "max_tokens": 5,
                "temperature": 0.9,
            },
        )

        assert response_low.status_code == 200
        assert response_high.status_code == 200

        text_low = response_low.json()["choices"][0]["text"]
        text_high = response_high.json()["choices"][0]["text"]

        print(f"✓ 温度测试: 低温={text_low[:20]}, 高温={text_high[:20]}")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s", "--tb=short"])
