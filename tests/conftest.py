"""
共享的 pytest fixtures

提供 session-level 的模型实例，确保每个模型在整个测试会话中只加载一次。
这大大减少了测试运行时间，特别是在运行多个测试文件时。
"""

from pathlib import Path

import pytest
import torch

# ============================================================================
# Qwen 1.8B Model Fixtures
# ============================================================================


@pytest.fixture(scope="session")
def qwen1_model_path():
    """
    Qwen 1.8B 模型路径

    Returns:
        str: 模型路径

    Raises:
        pytest.skip: 如果模型不存在
    """
    path = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--Qwen--Qwen-1_8B"
        / "snapshots"
        / "fa6e214ccbbc6a55235c26ef406355b6bfdf5eed"
    )
    if not path.exists():
        pytest.skip(f"Qwen 1.8B 模型未找到: {path}")
    return str(path)


@pytest.fixture(scope="session")
def qwen1_model(qwen1_model_path):
    """
    Session-level Qwen 1.8B 模型实例

    整个测试会话中只加载一次，所有测试文件共享此实例。

    Args:
        qwen1_model_path: Qwen 1.8B 模型路径

    Yields:
        model: 加载的模型实例
    """
    from minillm import load_model

    print(f"\n[conftest] 加载 Qwen 1.8B 模型: {qwen1_model_path}")
    model = load_model(qwen1_model_path, device="cuda")
    model.eval()

    yield model

    # 清理
    print("\n[conftest] 清理 Qwen 1.8B 模型")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================================
# Qwen3.5 0.8B Model Fixtures
# ============================================================================


def find_latest_snapshot(base_path: Path) -> Path | None:
    """
    查找最新的模型快照

    Args:
        base_path: 模型快照目录的父目录

    Returns:
        Path | None: 最新快照的路径，如果不存在则返回 None
    """
    if not base_path.exists():
        return None
    snapshots = [d for d in base_path.iterdir() if d.is_dir()]
    return snapshots[0] if snapshots else None


@pytest.fixture(scope="session")
def qwen35_model_path():
    """
    Qwen3.5 0.8B 模型路径

    自动查找最新的快照版本。

    Returns:
        str: 模型路径

    Raises:
        pytest.skip: 如果模型不存在
    """
    base_path = (
        Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3.5-0.8B" / "snapshots"
    )
    snapshot_path = find_latest_snapshot(base_path)
    if snapshot_path is None or not snapshot_path.exists():
        pytest.skip(f"Qwen3.5 0.8B 模型未找到: {base_path}")
    return str(snapshot_path)


@pytest.fixture(scope="session")
def qwen35_model(qwen35_model_path):
    """
    Session-level Qwen3.5 0.8B 模型实例

    整个测试会话中只加载一次，所有测试文件共享此实例。

    Args:
        qwen35_model_path: Qwen3.5 0.8B 模型路径

    Yields:
        model: 加载的模型实例
    """
    from minillm import load_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[conftest] 加载 Qwen3.5 0.8B 模型: {qwen35_model_path}")
    model = load_model(qwen35_model_path, device=device)
    model.eval()

    yield model

    # 清理
    print("\n[conftest] 清理 Qwen3.5 0.8B 模型")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================================
# 通用 Fixtures
# ============================================================================


@pytest.fixture(scope="session")
def device():
    """
    获取可用的设备

    Returns:
        str: "cuda" 或 "cpu"
    """
    return "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================================
# HTTP 测试 Fixtures
# ============================================================================

# HTTP 测试覆盖的模型（参数化，每个模型各跑一遍完整套件）
HTTP_TEST_MODEL_KEYS = ["qwen1", "qwen35"]


@pytest.fixture(scope="session", params=HTTP_TEST_MODEL_KEYS)
def http_model_key(request):
    """当前 HTTP 测试使用的模型标识"""
    return request.param


@pytest.fixture(scope="session")
def http_model_path(http_model_key, request):
    """
    当前 HTTP 测试使用的模型路径

    通过 request.getfixturevalue 按需解析，某个模型缺失时只 skip 对应参数。
    """
    if http_model_key == "qwen1":
        return request.getfixturevalue("qwen1_model_path")
    return request.getfixturevalue("qwen35_model_path")


@pytest.fixture(scope="session")
def http_test_client(http_model_key, http_model_path):
    """
    Session-level FastAPI TestClient（按模型参数化）

    每个模型创建一次 FastAPI app。teardown 时完整释放资源
    （AsyncEngine、模型权重、app_state），保证下一个模型加载时不会 OOM。
    """
    from fastapi.testclient import TestClient

    from minillm.server.app import create_app
    from minillm.server.dependencies import app_state, get_inference_service

    print(f"\n[conftest] 创建 FastAPI app ({http_model_key}): {http_model_path}")

    # 创建应用（内部会加载模型）
    app = create_app(
        model_path=http_model_path,
        device="cuda",
        max_concurrent=4,
        max_model_len=2048,
    )

    # 创建测试客户端
    client = TestClient(app)

    print("[conftest] FastAPI TestClient 创建完成")

    yield client

    # 清理：先关 AsyncEngine，再卸载模型权重，最后重置全局状态
    print(f"\n[conftest] 清理 FastAPI TestClient ({http_model_key})")
    try:
        # 关闭 InferenceService 的 AsyncEngine
        inference_service = get_inference_service()
        inference_service.shutdown(timeout=5.0)
        print("[conftest] InferenceService 已关闭")
    except Exception as e:
        print(f"[conftest] 清理 InferenceService 时出错: {e}")

    try:
        if app_state.model_manager is not None:
            app_state.model_manager.unload()
            print("[conftest] 模型已卸载")
    except Exception as e:
        print(f"[conftest] 卸载模型时出错: {e}")

    app_state.inference_service = None
    app_state.model_manager = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
