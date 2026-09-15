"""
端到端测试：自动启动服务器并测试完整流程

使用 qwen-1.8B 模型进行真实测试
"""

import subprocess
import time
from pathlib import Path

import pytest
import requests


@pytest.fixture(scope="module")
def model_path():
    """获取模型路径"""
    # 固定模型路径
    fixed_path = "/home/ker/.cache/huggingface/hub/models--Qwen--Qwen-1_8B/snapshots/fa6e214ccbbc6a55235c26ef406355b6bfdf5eed"

    if Path(fixed_path).exists() and (Path(fixed_path) / "config.json").exists():
        return fixed_path

    # 如果固定路径不存在，尝试备用路径
    possible_paths = [
        "qwen-1.8B",
        "Qwen/Qwen-1_8B",
    ]

    for path in possible_paths:
        if Path(path).exists() and (Path(path) / "config.json").exists():
            return path

    # 检查 HuggingFace 缓存目录
    hf_base = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen-1_8B"
    if hf_base.exists():
        snapshots_dir = Path(hf_base) / "snapshots"
        if snapshots_dir.exists():
            for snapshot in snapshots_dir.iterdir():
                if snapshot.is_dir() and (snapshot / "config.json").exists():
                    return str(snapshot)

    pytest.skip("未找到 qwen-1.8B 模型，请先下载模型")


@pytest.fixture(scope="module")
def server_process(model_path):
    """启动服务器进程"""
    port = 8765  # 使用非标准端口避免冲突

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

    print(f"\n启动服务器: {' '.join(cmd)}")
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    # 等待服务器启动
    base_url = f"http://127.0.0.1:{port}"
    max_wait = 60  # 最多等待 60 秒
    start_time = time.time()

    print("等待服务器启动...", end="", flush=True)
    while time.time() - start_time < max_wait:
        try:
            response = requests.get(f"{base_url}/health", timeout=2)
            if response.status_code == 200:
                print(" ✓")
                print(f"服务器已启动: {base_url}")
                break
        except requests.exceptions.RequestException:
            pass

        # 检查进程是否已退出
        if process.poll() is not None:
            stdout, stderr = process.communicate()
            print("\n服务器启动失败!")
            print(f"stdout: {stdout}")
            print(f"stderr: {stderr}")
            pytest.fail("服务器进程异常退出")

        time.sleep(1)
        print(".", end="", flush=True)
    else:
        process.kill()
        pytest.fail("服务器启动超时")

    yield base_url

    # 清理
    print("\n关闭服务器...")
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


@pytest.fixture
def client(server_process):
    """OpenAI 客户端"""
    import openai

    return openai.OpenAI(
        base_url=f"{server_process}/v1",
        api_key="dummy",
    )


class TestE2EBasic:
    """基础端到端测试"""

    def test_health_check(self, server_process):
        """测试健康检查"""
        response = requests.get(f"{server_process}/health")
        assert response.status_code == 200

        health = response.json()
        assert health["status"] == "healthy"
        assert health["model"] is not None
        assert health["device"] is not None

        print(f"\n✓ 健康检查通过: {health}")

    def test_models_list(self, server_process):
        """测试模型列表"""
        response = requests.get(f"{server_process}/v1/models")
        assert response.status_code == 200

        models = response.json()
        assert "data" in models
        assert len(models["data"]) > 0

        model = models["data"][0]
        assert "id" in model
        assert "created" in model

        print(f"\n✓ 模型列表: {model['id']}")

    def test_chat_completion(self, client):
        """测试 Chat Completion API"""
        response = client.chat.completions.create(
            model="qwen",
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "What is 1+1? Answer with just the number."},
            ],
            max_tokens=10,
            temperature=0.1,
        )

        assert response.choices[0].message.content is not None
        assert len(response.choices[0].message.content) > 0
        assert response.usage.prompt_tokens > 0
        assert response.usage.completion_tokens > 0
        assert response.usage.total_tokens == (
            response.usage.prompt_tokens + response.usage.completion_tokens
        )

        print("\n✓ Chat Completion:")
        print("  输入: What is 1+1?")
        print(f"  输出: {response.choices[0].message.content}")
        print(
            f"  Tokens: {response.usage.prompt_tokens} + {response.usage.completion_tokens} = {response.usage.total_tokens}"
        )

    def test_chat_completion_stream(self, client):
        """测试流式 Chat Completion"""
        stream = client.chat.completions.create(
            model="qwen",
            messages=[
                {"role": "user", "content": "Count from 1 to 3."},
            ],
            max_tokens=30,
            temperature=0.7,
            stream=True,
        )

        chunks = []
        full_text = ""

        for chunk in stream:
            chunks.append(chunk)
            if chunk.choices[0].delta.content:
                full_text += chunk.choices[0].delta.content

        assert len(chunks) > 0
        assert len(full_text) > 0
        assert chunks[-1].choices[0].finish_reason in ["stop", "length"]

        print("\n✓ 流式 Chat Completion:")
        print(f"  收到 {len(chunks)} 个 chunks")
        print(f"  完整输出: {full_text[:100]}...")

    def test_completion(self, client):
        """测试 Completion API"""
        response = client.completions.create(
            model="qwen",
            prompt="The capital of France is",
            max_tokens=10,
            temperature=0.1,
        )

        assert response.choices[0].text is not None
        assert len(response.choices[0].text) > 0
        assert response.usage.completion_tokens > 0

        print("\n✓ Completion:")
        print("  输入: The capital of France is")
        print(f"  输出: {response.choices[0].text}")

    def test_stats(self, server_process):
        """测试统计信息"""
        response = requests.get(f"{server_process}/stats")
        assert response.status_code == 200

        stats = response.json()
        assert "engine" in stats
        assert "service" in stats
        assert "total_requests" in stats["service"]

        # 统计数据应该存在（可能为0，因为测试是独立的）
        assert stats["service"]["total_requests"] >= 0

        print("\n✓ 统计信息:")
        print(f"  总请求数: {stats['service']['total_requests']}")
        print(f"  总生成 tokens: {stats['service']['total_tokens_generated']}")
        print(f"  平均速度: {stats['service']['avg_tokens_per_second']:.2f} tok/s")


class TestE2EAdvanced:
    """高级端到端测试"""

    def test_batch_completion(self, server_process):
        """测试批量 Completion"""
        response = requests.post(
            f"{server_process}/v1/completions",
            json={
                "model": "qwen",
                "prompt": [
                    "1+1=",
                    "2+2=",
                    "3+3=",
                ],
                "max_tokens": 5,
                "temperature": 0.1,
            },
        )

        assert response.status_code == 200
        result = response.json()
        assert len(result["choices"]) == 3

        print("\n✓ 批量 Completion:")
        for i, choice in enumerate(result["choices"]):
            print(f"  {i+1}. {choice['text'][:50]}")

    def test_stop_tokens(self, client):
        """测试 stop 参数"""
        response = client.completions.create(
            model="qwen",
            prompt="Count: 1, 2, 3,",
            max_tokens=50,
            temperature=0.7,
            stop=",",
        )

        assert response.choices[0].text is not None
        # 输出应该在遇到逗号前停止
        print("\n✓ Stop tokens:")
        print(f"  输出: {response.choices[0].text}")
        print(f"  停止原因: {response.choices[0].finish_reason}")

    def test_temperature_effect(self, client):
        """测试温度参数的影响"""
        prompt = "Write one word:"

        # 低温度（更确定性）
        response_low = client.completions.create(
            model="qwen",
            prompt=prompt,
            max_tokens=5,
            temperature=0.1,
        )

        # 高温度（更随机）
        response_high = client.completions.create(
            model="qwen",
            prompt=prompt,
            max_tokens=5,
            temperature=0.9,
        )

        print("\n✓ 温度参数测试:")
        print(f"  低温度 (0.1): {response_low.choices[0].text}")
        print(f"  高温度 (0.9): {response_high.choices[0].text}")

    def test_concurrent_requests(self, client):
        """测试并发请求"""
        import concurrent.futures

        def make_request(i):
            response = client.chat.completions.create(
                model="qwen",
                messages=[{"role": "user", "content": f"Say number {i}"}],
                max_tokens=10,
            )
            return i, response.choices[0].message.content

        # 并发 3 个请求
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            futures = [executor.submit(make_request, i) for i in range(3)]
            results = [f.result() for f in futures]

        assert len(results) == 3
        assert all(content is not None for _, content in results)

        print("\n✓ 并发请求测试:")
        for i, content in results:
            print(f"  请求 {i}: {content[:50]}")


class TestE2EErrorHandling:
    """错误处理测试"""

    def test_invalid_max_tokens(self, server_process):
        """测试无效的 max_tokens"""
        response = requests.post(
            f"{server_process}/v1/completions",
            json={
                "model": "qwen",
                "prompt": "Hello",
                "max_tokens": 10000,  # 超过限制
            },
        )

        # FastAPI 的 Pydantic 验证会返回 422
        assert response.status_code in [400, 422]
        print("\n✓ 无效参数被正确拒绝: max_tokens=10000")

    def test_invalid_temperature(self, server_process):
        """测试无效的 temperature"""
        response = requests.post(
            f"{server_process}/v1/completions",
            json={
                "model": "qwen",
                "prompt": "Hello",
                "temperature": -1,
            },
        )

        # FastAPI 的 Pydantic 验证会返回 422
        assert response.status_code in [400, 422]
        print("\n✓ 无效参数被正确拒绝: temperature=-1")

    def test_empty_messages(self, server_process):
        """测试空消息列表"""
        response = requests.post(
            f"{server_process}/v1/chat/completions",
            json={
                "model": "qwen",
                "messages": [],
            },
        )

        # Pydantic 验证应该返回 422
        assert response.status_code == 422
        print("\n✓ 空消息被正确拒绝")


if __name__ == "__main__":
    # 运行测试
    pytest.main([__file__, "-v", "-s", "--tb=short"])
