#!/usr/bin/env python3
"""
测试 path_utils 模块
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/home/ker/code/Learn_AI_Infra")

from mini_inference_engine.utils.path_utils import resolve_model_path, validate_model_directory


def test_resolve_local_path():
    """测试本地路径解析"""
    print("测试1: resolve_local_path")

    # 测试已存在的目录
    path = "/home/ker/.cache/huggingface/hub/models--Qwen--Qwen-1_8B/snapshots/fa6e214ccbbc6a55235c26ef406355b6bfdf5eed"
    resolved = resolve_model_path(path)
    assert resolved == path
    print(f"  ✅ 已存在的路径解析正确: {resolved}")

    # 测试用户目录展开
    with tempfile.TemporaryDirectory() as tmpdir:
        test_path = tmpdir
        resolved = resolve_model_path(test_path)
        assert Path(resolved).is_absolute()
        print(f"  ✅ 临时目录路径解析正确: {resolved}")


def test_resolve_invalid_path():
    """测试无效路径"""
    print("\n测试2: resolve_invalid_path")

    try:
        resolve_model_path("non_existent_model")
        raise AssertionError("应该抛出异常")
    except ValueError as e:
        print(f"  ✅ 正确抛出异常: {str(e)[:50]}...")


def test_validate_model_directory():
    """测试模型目录验证"""
    print("\n测试3: validate_model_directory")

    # 测试有效的模型目录
    path = "/home/ker/.cache/huggingface/hub/models--Qwen--Qwen-1_8B/snapshots/fa6e214ccbbc6a55235c26ef406355b6bfdf5eed"
    is_valid, error_msg = validate_model_directory(path)
    assert is_valid
    print("  ✅ 有效的模型目录验证通过")

    # 测试无效的目录（缺少config.json）
    with tempfile.TemporaryDirectory() as tmpdir:
        is_valid, error_msg = validate_model_directory(tmpdir)
        assert not is_valid
        assert "config.json" in error_msg
        print(f"  ✅ 缺少config.json的目录正确识别: {error_msg}")


def main():
    print("=" * 60)
    print("path_utils 单元测试")
    print("=" * 60)

    try:
        test_resolve_local_path()
        test_resolve_invalid_path()
        test_validate_model_directory()

        print("\n" + "=" * 60)
        print("✅ 所有测试通过！")
        print("=" * 60)
    except Exception as e:
        print("\n" + "=" * 60)
        print(f"❌ 测试失败: {e}")
        print("=" * 60)
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
