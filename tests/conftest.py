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


@pytest.fixture(scope="session")
def http_test_client(qwen1_model_path):
    """
    Session-level FastAPI TestClient

    整个测试会话中只创建一次 FastAPI app，所有 HTTP 测试共享此实例。
    这样可以避免重复加载模型，大幅提升测试速度。

    Args:
        qwen1_model_path: Qwen 1.8B 模型路径

    Returns:
        TestClient: FastAPI 测试客户端
    """
    from fastapi.testclient import TestClient

    from minillm.server.app import create_app
    from minillm.server.dependencies import get_inference_service

    print(f"\n[conftest] 创建 FastAPI app: {qwen1_model_path}")

    # 创建应用（内部会加载模型）
    app = create_app(
        model_path=qwen1_model_path,
        device="cuda",
        max_concurrent=4,
        max_model_len=2048,
    )

    # 创建测试客户端
    client = TestClient(app)

    print("[conftest] FastAPI TestClient 创建完成")

    yield client

    # 清理
    print("\n[conftest] 清理 FastAPI TestClient")
    try:
        # 关闭 InferenceService 的 AsyncEngine
        inference_service = get_inference_service()
        inference_service.shutdown(timeout=5.0)
        print("[conftest] InferenceService 已关闭")
    except Exception as e:
        print(f"[conftest] 清理 InferenceService 时出错: {e}")
