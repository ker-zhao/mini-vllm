"""
测试 path_utils 模块
"""

import tempfile
from pathlib import Path

from minillm.utils.path_utils import resolve_model_path, validate_model_directory


def test_resolve_local_path():
    """测试本地路径解析"""
    print("测试1: resolve_local_path")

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

    # 测试无效的目录（缺少config.json）
    with tempfile.TemporaryDirectory() as tmpdir:
        is_valid, error_msg = validate_model_directory(tmpdir)
        assert not is_valid
        assert "config.json" in error_msg
        print(f"  ✅ 缺少config.json的目录正确识别: {error_msg}")


if __name__ == "__main__":
    import pytest

    pytest.main([__file__, "-v"])
