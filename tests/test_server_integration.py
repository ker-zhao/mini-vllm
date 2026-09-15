"""
集成测试：测试完整的服务端到端流程

自动启动服务器进行测试
"""

import subprocess
import time
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def model_path():
    """获取模型路径"""
    # 固定模型路径
    fixed_path = "/home/ker/.cache/huggingface/hub/models--Qwen--Qwen-1_8B/snapshots/fa6e214ccbbc6a55235c26ef406355b6bfdf5eed"

    if Path(fixed_path).exists() and (Path(fixed_path) / "config.json").exists():
        return fixed_path

    pytest.skip("未找到 qwen-1.8B 模型")


@pytest.fixture(scope="module")
def server_process(model_path):
    """启动服务器进程"""
    port = 8767  # 使用不同端口避免与其他测试冲突
    import requests

    # 启动服务器
    cmd = [
        "minillm",
        "serve",
        "--model",
        model_path,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--device",
        "cuda",
        "--max-concurrent",
        "4",
    ]

    print(f"\n启动测试服务器: {' '.join(cmd)}")
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,  # 合并 stderr 到 stdout
        text=True,
        bufsize=1,  # 行缓冲
    )

    # 等待服务器启动
    base_url = f"http://127.0.0.1:{port}"
    max_wait = 120  # 增加到 120 秒，因为需要加载模型
    start_time = time.time()

    print("等待服务器启动...", end="", flush=True)
    server_ready = False

    while time.time() - start_time < max_wait:
        try:
            response = requests.get(f"{base_url}/health", timeout=2)
            if response.status_code == 200:
                print(" ✓")
                print(f"服务器已启动: {base_url}")
                server_ready = True
                break
        except requests.exceptions.RequestException:
            pass

        # 检查进程是否已退出
        if process.poll() is not None:
            stdout, _ = process.communicate()
            print("\n服务器进程异常退出!")
            print(f"输出:\n{stdout}")
            pytest.fail("服务器进程异常退出")

        time.sleep(2)
        print(".", end="", flush=True)

    if not server_ready:
        # 超时，尝试获取进程输出
        process.terminate()
        try:
            stdout, _ = process.communicate(timeout=5)
            print(f"\n服务器启动超时，进程输出:\n{stdout}")
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        pytest.fail("服务器启动超时")

    yield base_url

    # 清理：关闭服务器
    print("\n关闭测试服务器...")
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
    print("服务器已关闭")


@pytest.fixture
def base_url(server_process):
    """API 基础 URL"""
    return server_process


@pytest.fixture
def client(base_url):
    """OpenAI 客户端"""
    import openai

    return openai.OpenAI(
        base_url=f"{base_url}/v1",
        api_key="dummy",
    )


@pytest.mark.slow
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
        from openai import UnprocessableEntityError

        with pytest.raises(UnprocessableEntityError):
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
        assert response.status_code == 422  # Pydantic 验证错误返回 422

        # 测试无效的 temperature
        response = requests.post(
            f"{base_url}/v1/completions",
            json={
                "model": "test",
                "prompt": "Hello",
                "temperature": -1,  # 无效值
            },
        )
        assert response.status_code == 422  # Pydantic 验证错误返回 422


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
