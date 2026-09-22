"""
HTTP API 集成测试

使用 FastAPI TestClient 测试完整的 HTTP API 功能，包括：
- 基础功能：health check, models list, completion, chat
- API 一致性：验证 API 输出与直接调用 Engine 的一致性
- 流式输出：测试 streaming 功能
- 错误处理：参数验证、边界条件
- 高级功能：并发请求、批量处理、stop tokens

使用共享的 http_test_client fixture，避免重复加载模型。
"""

import json
from pathlib import Path

import pytest
import torch

from minillm import Engine, SchedulerConfig
from minillm.generation import GenerationRequest
from minillm.server.routes import ENABLE_CHAT_API

# chat 接口当前整体停用（minillm/server/routes.py 的 ENABLE_CHAT_API=False）：
# 停用期间聊天相关用例自动跳过，接口恢复后无需改动即可继续生效。
chat_api_required = pytest.mark.skipif(not ENABLE_CHAT_API, reason="Chat API 已停用")

# Baseline 结果缓存目录（文件名带模型 key，两个模型各自缓存）
BASELINE_CACHE_DIR = "/tmp"


def _baseline_cache_path(model_key: str) -> Path:
    return Path(BASELINE_CACHE_DIR) / f"minillm_baseline_cache_{model_key}.json"


# ============================================================
# Module-level Fixtures（整个模块只初始化一次）
# ============================================================


@pytest.fixture(scope="module")
def baseline_results(http_model_key, http_test_client):
    """生成或加载 baseline 结果（module-level，按模型区分缓存文件）"""
    cache_path = _baseline_cache_path(http_model_key)
    if cache_path.exists():
        print("\n✓ 从缓存加载 baseline 结果")
        with cache_path.open() as f:
            return json.load(f)

    print("\n生成 Baseline 结果...")

    # 模型和 tokenizer 直接复用 HTTP 服务已加载的实例，避免第二份权重占显存
    from minillm.server.dependencies import app_state

    model = app_state.model_manager.model
    tokenizer = app_state.model_manager.tokenizer

    # 创建 Engine（模型声明不支持 PagedAttention 时关闭，与 HTTP 服务行为一致）
    config = SchedulerConfig(
        eos_token_id=tokenizer.eos_token_id,
        max_model_len=2048,
        max_num_seqs=8,
        enable_paged_attention=model.supports_paged_attention,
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
    with cache_path.open("w") as f:
        json.dump(baseline_results, f, indent=2, ensure_ascii=False)

    # 清理（model 归 app_state 所有，不在这里释放）
    del engine
    torch.cuda.empty_cache()

    print("✓ Baseline 生成完成\n")
    return baseline_results


# ============================================================
# 测试类：基础功能
# ============================================================


@pytest.mark.slow
class TestAPIBasicFunctionality:
    """测试 API 基础功能"""

    def test_health_check(self, http_test_client):
        """测试健康检查"""
        response = http_test_client.get("/health")
        assert response.status_code == 200

        health = response.json()
        assert health["status"] == "healthy"
        assert "model" in health
        assert "device" in health

        print(f"✓ 健康检查通过: {health}")

    def test_models_list(self, http_test_client):
        """测试模型列表"""
        response = http_test_client.get("/v1/models")
        assert response.status_code == 200

        models = response.json()
        assert "data" in models
        assert len(models["data"]) > 0
        assert "id" in models["data"][0]

        print(f"✓ 模型列表: {models['data'][0]['id']}")

    def test_completion_basic(self, http_test_client):
        """测试基础 Completion"""
        response = http_test_client.post(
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

    @chat_api_required
    def test_chat_completion_basic(self, http_test_client):
        """测试基础 Chat Completion"""
        response = http_test_client.post(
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

    def test_stats_endpoint(self, http_test_client):
        """测试统计信息端点"""
        response = http_test_client.get("/stats")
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

    def test_greedy_generation_short(self, baseline_results, http_test_client):
        """测试短文本的 greedy generation 一致性"""
        case_name = "short_greedy"
        baseline = baseline_results[case_name]

        # 通过 API 生成
        response = http_test_client.post(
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

    def test_greedy_generation_longer(self, baseline_results, http_test_client):
        """测试较长文本的一致性"""
        case_name = "longer_greedy"
        baseline = baseline_results[case_name]

        response = http_test_client.post(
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

    def test_math_question(self, baseline_results, http_test_client):
        """测试数学问题的一致性"""
        case_name = "math_question"
        baseline = baseline_results[case_name]

        response = http_test_client.post(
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

    def test_streaming_completion(self, http_test_client):
        """测试流式 Completion"""
        response = http_test_client.post(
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

    @chat_api_required
    def test_streaming_chat_completion(self, http_test_client):
        """测试流式 Chat Completion"""
        response = http_test_client.post(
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

    def test_invalid_max_tokens(self, http_test_client):
        """测试无效的 max_tokens"""
        response = http_test_client.post(
            "/v1/completions",
            json={
                "model": "qwen",
                "prompt": "Hello",
                "max_tokens": 10000,  # 超过限制
            },
        )

        assert response.status_code == 422  # Pydantic 验证错误

        print("✓ 无效 max_tokens 被正确拒绝")

    def test_invalid_temperature(self, http_test_client):
        """测试无效的 temperature"""
        response = http_test_client.post(
            "/v1/completions",
            json={
                "model": "qwen",
                "prompt": "Hello",
                "temperature": -1.0,  # 无效值
            },
        )

        assert response.status_code == 422

        print("✓ 无效 temperature 被正确拒绝")

    def test_invalid_top_p(self, http_test_client):
        """测试无效的 top_p"""
        response = http_test_client.post(
            "/v1/completions",
            json={
                "model": "qwen",
                "prompt": "Hello",
                "top_p": 1.5,  # 超出范围
            },
        )

        assert response.status_code == 422

        print("✓ 无效 top_p 被正确拒绝")

    @chat_api_required
    def test_empty_messages(self, http_test_client):
        """测试空消息列表"""
        response = http_test_client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen",
                "messages": [],
            },
        )

        assert response.status_code == 422

        print("✓ 空消息列表被正确拒绝")

    @pytest.mark.skipif(ENABLE_CHAT_API, reason="Chat API 已恢复，无需检查停用行为")
    def test_chat_api_disabled(self, http_test_client):
        """停用期间 chat 接口应返回 501，并提示改用 /v1/completions"""
        response = http_test_client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )

        assert response.status_code == 501
        assert "/v1/completions" in response.json()["detail"]

        print("✓ Chat API 当前已停用（501）")


# ============================================================
# 测试类：高级功能
# ============================================================


@pytest.mark.slow
class TestAPIAdvanced:
    """测试高级功能"""

    def test_batch_completion(self, http_test_client):
        """测试批量 Completion"""
        response = http_test_client.post(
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
            print(f"  批量 {i + 1}: {choice['text'][:30]}")

        print("✓ 批量处理测试通过")

    def test_stop_tokens(self, http_test_client):
        """测试 stop 参数（非流式）：命中后停止，且停止文本不出现在输出里"""
        response = http_test_client.post(
            "/v1/completions",
            json={
                "model": "qwen",
                "prompt": "Count: 1, 2, 3,",
                "max_tokens": 50,
                "temperature": 0.0,
                "stop": [","],
            },
        )

        assert response.status_code == 200
        result = response.json()

        text = result["choices"][0]["text"]
        finish_reason = result["choices"][0]["finish_reason"]

        assert finish_reason == "stop_token"
        assert not text.endswith(",")
        assert "," not in text

        print(f"✓ Stop tokens: '{text}' (reason: {finish_reason})")

    def test_stop_tokens_stream_matches_non_stream(self, http_test_client):
        """流式输出也必须剥离停止文本，且与非流式结果一致"""
        payload = {
            "model": "qwen",
            "prompt": "Count: 1, 2, 3,",
            "max_tokens": 50,
            "temperature": 0.0,
            "stop": [","],
        }

        non_stream = http_test_client.post("/v1/completions", json=payload).json()

        response = http_test_client.post("/v1/completions", json={**payload, "stream": True})
        assert response.status_code == 200

        stream_text = ""
        stream_reason = None
        for line in response.content.decode("utf-8").strip().split("\n"):
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            choice = json.loads(data)["choices"][0]
            stream_text += choice["text"]
            if choice["finish_reason"] is not None:
                stream_reason = choice["finish_reason"]

        assert stream_reason == "stop_token"
        assert "," not in stream_text
        assert stream_text == non_stream["choices"][0]["text"]

        print(f"✓ 流式 stop 一致: '{stream_text}' (reason: {stream_reason})")

    def test_multitoken_stop_sequence(self, http_test_client):
        """多 token 的 stop 字符串必须整体匹配，不能命中其中一部分就截断"""
        payload = {
            "model": "qwen",
            "prompt": "中国的首都是",
            "max_tokens": 60,
            "temperature": 0.0,
        }

        # 先无 stop 生成一次，从真实输出里取一个多字符子串作为停止字符串，
        # 这样断言不依赖具体模型输出什么内容
        full_text = http_test_client.post("/v1/completions", json=payload).json()["choices"][0][
            "text"
        ]
        assert len(full_text) > 8, f"生成内容过短，无法构造停止字符串: {full_text!r}"

        stop = full_text[2:6]
        assert len(stop) >= 2

        result = http_test_client.post("/v1/completions", json={**payload, "stop": [stop]}).json()
        text = result["choices"][0]["text"]
        finish_reason = result["choices"][0]["finish_reason"]

        # 命中完整的 stop 序列才停止；停止文本本身不出现在输出里
        assert finish_reason == "stop_token"
        assert stop not in text
        assert not text.endswith(stop)
        # 停止之前的内容应与完整生成的前缀一致
        assert full_text.startswith(text)

        print(f"✓ 多 token stop: '{text}' (stop={stop!r}, reason={finish_reason})")

    def test_stop_sequence_counted_in_usage(self, http_test_client):
        """停止序列计入 completion_tokens —— 它们确实被模型生成了

        与 vLLM 一致：token 序列不截断，只在文本输出里排除停止序列。
        """
        from minillm.server.dependencies import app_state

        tokenizer = app_state.model_manager.tokenizer
        payload = {
            "model": "qwen",
            "prompt": "中国的首都是",
            "max_tokens": 60,
            "temperature": 0.0,
        }

        full_text = http_test_client.post("/v1/completions", json=payload).json()["choices"][0][
            "text"
        ]
        stop = full_text[2:6]

        result = http_test_client.post("/v1/completions", json={**payload, "stop": [stop]}).json()
        text = result["choices"][0]["text"]
        completion_tokens = result["usage"]["completion_tokens"]

        # 返回文本的 token 数
        returned_tokens = len(tokenizer.encode(text, add_special_tokens=False))

        # 计入了未返回的停止序列，因此计数严格大于返回文本的 token 数
        assert completion_tokens > returned_tokens, (
            f"completion_tokens={completion_tokens} 未包含停止序列 "
            f"(返回文本仅 {returned_tokens} tokens)"
        )
        # 停止序列本身很短，超出部分不应过多
        stop_tokens = len(tokenizer.encode(stop, add_special_tokens=False))
        assert completion_tokens <= returned_tokens + stop_tokens + 1

        print(
            f"✓ 计数含停止序列: completion_tokens={completion_tokens} "
            f"> 返回文本 {returned_tokens} tokens"
        )

    def test_concurrent_requests(self, http_test_client):
        """测试并发请求"""
        import concurrent.futures

        def make_request(i):
            response = http_test_client.post(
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

    def test_temperature_effect(self, http_test_client):
        """测试温度参数的影响"""
        prompt = "Write one word:"

        # 低温度（更确定性）
        response_low = http_test_client.post(
            "/v1/completions",
            json={
                "model": "qwen",
                "prompt": prompt,
                "max_tokens": 5,
                "temperature": 0.1,
            },
        )

        # 高温度（更随机）
        response_high = http_test_client.post(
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
