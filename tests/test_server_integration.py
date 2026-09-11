"""
集成测试：测试完整的服务端到端流程

需要先启动服务器：
    minillm serve --model /path/to/model --port 8000
"""

import pytest


@pytest.fixture
def base_url():
    """API 基础 URL"""
    return "http://localhost:8000"


@pytest.fixture
def client(base_url):
    """OpenAI 客户端"""
    import openai

    return openai.OpenAI(
        base_url=f"{base_url}/v1",
        api_key="dummy",
    )


class TestServerIntegration:
    """服务器集成测试"""

    def test_health_check(self, base_url):
        """测试健康检查"""
        import requests

        response = requests.get(f"{base_url}/health")
        assert response.status_code == 200

        health = response.json()
        assert health["status"] == "healthy"
        assert "model" in health
        assert "device" in health

    def test_models_list(self, base_url):
        """测试模型列表"""
        import requests

        response = requests.get(f"{base_url}/v1/models")
        assert response.status_code == 200

        models = response.json()
        assert "data" in models
        assert len(models["data"]) > 0
        assert "id" in models["data"][0]

    def test_chat_completion(self, client):
        """测试 Chat Completion"""
        response = client.chat.completions.create(
            model="test",
            messages=[
                {"role": "user", "content": "Hello"},
            ],
            max_tokens=20,
            temperature=0.7,
        )

        assert response.choices[0].message.content is not None
        assert len(response.choices[0].message.content) > 0
        assert response.usage.prompt_tokens > 0
        assert response.usage.completion_tokens > 0

    def test_chat_completion_stream(self, client):
        """测试流式 Chat Completion"""
        stream = client.chat.completions.create(
            model="test",
            messages=[
                {"role": "user", "content": "Count to 5"},
            ],
            max_tokens=30,
            temperature=0.7,
            stream=True,
        )

        chunks = list(stream)
        assert len(chunks) > 0

        # 检查有内容的 chunk
        has_content = False
        for chunk in chunks:
            if chunk.choices[0].delta.content:
                has_content = True
                break

        assert has_content

    def test_completion(self, client):
        """测试 Completion"""
        response = client.completions.create(
            model="test",
            prompt="The capital of France is",
            max_tokens=20,
            temperature=0.7,
        )

        assert response.choices[0].text is not None
        assert len(response.choices[0].text) > 0
        assert response.usage.completion_tokens > 0

    def test_batch_completion(self, base_url):
        """测试批量 Completion"""
        import requests

        response = requests.post(
            f"{base_url}/v1/completions",
            json={
                "model": "test",
                "prompt": ["Hello", "Hi", "Hey"],
                "max_tokens": 10,
                "temperature": 0.7,
            },
        )

        assert response.status_code == 200
        result = response.json()
        assert len(result["choices"]) == 3

    def test_stats(self, base_url):
        """测试统计信息"""
        import requests

        response = requests.get(f"{base_url}/stats")
        assert response.status_code == 200

        stats = response.json()
        assert "engine" in stats
        assert "service" in stats
        assert "total_requests" in stats["service"]

    def test_error_handling(self, client):
        """测试错误处理"""
        from openai import BadRequestError

        with pytest.raises(BadRequestError):
            # 无效的参数应该抛出异常
            client.chat.completions.create(
                model="test",
                messages=[
                    {"role": "user", "content": "Hello"},
                ],
                max_tokens=-1,  # 无效值
            )

    def test_parameter_validation(self, base_url):
        """测试参数验证"""
        import requests

        # 测试超大 max_tokens
        response = requests.post(
            f"{base_url}/v1/completions",
            json={
                "model": "test",
                "prompt": "Hello",
                "max_tokens": 10000,  # 超过限制
            },
        )
        assert response.status_code == 400

        # 测试无效的 temperature
        response = requests.post(
            f"{base_url}/v1/completions",
            json={
                "model": "test",
                "prompt": "Hello",
                "temperature": -1,  # 无效值
            },
        )
        assert response.status_code == 400


@pytest.mark.slow
class TestServerPerformance:
    """性能测试"""

    def test_concurrent_requests(self, client):
        """测试并发请求"""
        import concurrent.futures

        def make_request():
            response = client.chat.completions.create(
                model="test",
                messages=[{"role": "user", "content": "Hello"}],
                max_tokens=10,
            )
            return response.choices[0].message.content

        # 并发 5 个请求
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(make_request) for _ in range(5)]
            results = [f.result() for f in futures]

        assert len(results) == 5
        assert all(r is not None for r in results)

    def test_throughput(self, client):
        """测试吞吐量"""
        import time

        start = time.time()
        num_requests = 10

        for _ in range(num_requests):
            client.chat.completions.create(
                model="test",
                messages=[{"role": "user", "content": "Hi"}],
                max_tokens=10,
            )

        elapsed = time.time() - start
        qps = num_requests / elapsed

        print(f"\nThroughput: {qps:.2f} requests/s")
        assert qps > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
