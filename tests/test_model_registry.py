"""
测试 model registry 模块
"""

import torch.nn as nn

from minillm.models import get_model_class, list_supported_architectures, register_model


def test_list_architectures():
    """测试列出已注册的架构"""
    print("测试1: list_supported_architectures")

    archs = list_supported_architectures()
    print(f"  已注册的架构: {archs}")

    assert "LlamaForCausalLM" in archs
    assert "QWenLMHeadModel" in archs
    print("  ✅ 找到预期的架构")


def test_get_model_class():
    """测试获取模型类"""
    print("\n测试2: get_model_class")

    # 获取已注册的模型类
    llama_class = get_model_class("LlamaForCausalLM")
    print(f"  ✅ 成功获取 LlamaForCausalLM: {llama_class}")

    qwen_class = get_model_class("QWenLMHeadModel")
    print(f"  ✅ 成功获取 QWenLMHeadModel: {qwen_class}")


def test_get_unsupported_architecture():
    """测试获取不支持的架构"""
    print("\n测试3: get_unsupported_architecture")

    try:
        get_model_class("UnsupportedModel")
        raise AssertionError("应该抛出异常")
    except ValueError as e:
        print(f"  ✅ 正确抛出异常: {str(e)[:80]}...")


def test_register_new_model():
    """测试注册新模型"""
    print("\n测试4: register_new_model")

    @register_model("TestModel")
    class TestModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(10, 10)

    # 验证注册成功
    assert "TestModel" in list_supported_architectures()
    print("  ✅ TestModel 注册成功")

    # 验证可以获取
    test_class = get_model_class("TestModel")
    assert test_class == TestModel
    print("  ✅ 可以获取 TestModel 类")


def test_duplicate_registration():
    """测试重复注册"""
    print("\n测试5: duplicate_registration")

    try:

        @register_model("TestModel")  # 重复注册
        class AnotherTestModel(nn.Module):
            pass

        raise AssertionError("应该抛出异常")
    except ValueError as e:
        print(f"  ✅ 重复注册正确抛出异常: {str(e)}")


if __name__ == "__main__":
    import pytest

    pytest.main([__file__, "-v"])
