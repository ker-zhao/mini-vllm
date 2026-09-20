"""
核心工具类和数据结构测试

合并了以下测试文件：
- test_path_utils.py - 路径解析和验证工具
- test_model_registry.py - 模型注册表
- test_scheduler_output.py - 调度器输出数据结构
- test_model_runner_output.py - ModelRunner 输出数据结构
"""

import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from minillm.core.model_runner_output import ModelRunnerOutput
from minillm.models import get_model_class, list_supported_architectures, register_model
from minillm.scheduler.scheduler_output import ScheduledRequest, SchedulerOutput
from minillm.utils.dtype_utils import resolve_dtype
from minillm.utils.path_utils import resolve_model_path, validate_model_directory

# ============================================================
# dtype 工具测试
# ============================================================


class TestResolveDtype:
    """测试 dtype_utils.resolve_dtype"""

    def test_explicit_dtype_wins(self):
        """显式传入的 dtype 优先于 config"""

        class Config:
            torch_dtype = "float16"

        assert resolve_dtype(torch.float32, fallback_from=Config()) is torch.float32

    def test_fallback_to_config_string(self):
        """未显式指定时回退到 config 的 torch_dtype 字符串"""

        class Config:
            torch_dtype = "bfloat16"

        assert resolve_dtype(None, fallback_from=Config()) is torch.bfloat16

    def test_config_dtype_object_accepted(self):
        """config.torch_dtype 已是 torch.dtype 时直接使用"""

        class Config:
            torch_dtype = torch.float64

        assert resolve_dtype(None, fallback_from=Config()) is torch.float64

    def test_invalid_string_uses_default(self):
        """无法识别的字符串回退到默认值"""

        class Config:
            torch_dtype = "not_a_dtype"

        assert resolve_dtype(None, fallback_from=Config()) is torch.float16

    def test_missing_attribute_uses_default(self):
        """config 没有 torch_dtype 属性时回退到默认值"""

        class Config:
            pass

        assert resolve_dtype(None, fallback_from=Config()) is torch.float16

    def test_no_fallback_uses_default(self):
        """完全没有回退来源时使用默认值"""
        assert resolve_dtype(None) is torch.float16

    def test_custom_default_respected(self):
        """默认值可覆盖"""
        assert resolve_dtype(None, default=torch.float32) is torch.float32


# ============================================================
# 路径工具测试
# ============================================================


class TestPathUtils:
    """测试 path_utils 模块"""

    def test_resolve_local_path(self):
        """测试本地路径解析"""
        # 测试用户目录展开
        with tempfile.TemporaryDirectory() as tmpdir:
            test_path = tmpdir
            resolved = resolve_model_path(test_path)
            assert Path(resolved).is_absolute()

    def test_resolve_invalid_path(self):
        """测试无效路径"""
        with pytest.raises(ValueError):
            resolve_model_path("non_existent_model")

    def test_validate_model_directory(self):
        """测试模型目录验证"""
        # 测试无效的目录（缺少config.json）
        with tempfile.TemporaryDirectory() as tmpdir:
            is_valid, error_msg = validate_model_directory(tmpdir)
            assert not is_valid
            assert "config.json" in error_msg


# ============================================================
# 模型注册表测试
# ============================================================


class TestModelRegistry:
    """测试 model registry 模块"""

    def test_list_architectures(self):
        """测试列出已注册的架构"""
        archs = list_supported_architectures()
        assert "QWenLMHeadModel" in archs

    def test_get_model_class(self):
        """测试获取模型类"""
        # 获取已注册的模型类
        qwen_class = get_model_class("QWenLMHeadModel")
        assert qwen_class is not None

    def test_get_unsupported_architecture(self):
        """测试获取不支持的架构"""
        with pytest.raises(ValueError):
            get_model_class("UnsupportedModel")

    def test_register_new_model(self):
        """测试注册新模型"""

        @register_model("TestModelForRegistry")
        class TestModelForRegistry(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(10, 10)

        # 验证注册成功
        assert "TestModelForRegistry" in list_supported_architectures()

        # 验证可以获取
        test_class = get_model_class("TestModelForRegistry")
        assert test_class == TestModelForRegistry

    def test_duplicate_registration(self):
        """测试重复注册"""

        # 先注册一个模型
        @register_model("TestModelDuplicate")
        class TestModelDuplicate(nn.Module):
            pass

        # 尝试重复注册
        with pytest.raises(ValueError):

            @register_model("TestModelDuplicate")
            class AnotherTestModel(nn.Module):
                pass


# ============================================================
# Scheduler 输出数据结构测试
# ============================================================


class TestSchedulerOutput:
    """测试 Scheduler 输出数据结构"""

    def test_scheduled_request_creation(self):
        """测试 ScheduledRequest 创建"""
        req = ScheduledRequest(request_id="req-1", num_tokens=10)

        assert req.request_id == "req-1"
        assert req.num_tokens == 10

    def test_scheduler_output_empty(self):
        """测试空的 SchedulerOutput"""
        output = SchedulerOutput(scheduled_requests=[])

        assert output.is_empty
        assert output.num_scheduled_requests == 0
        assert output.num_prefill_tokens == 0
        assert output.num_decode_tokens == 0
        assert output.num_total_tokens == 0
        assert len(output.ignored_requests) == 0
        assert len(output.finished_request_ids) == 0

    def test_scheduler_output_with_requests(self):
        """测试包含请求的 SchedulerOutput"""
        requests = [
            ScheduledRequest(request_id="req-1", num_tokens=50),
            ScheduledRequest(request_id="req-2", num_tokens=1),
            ScheduledRequest(request_id="req-3", num_tokens=1),
        ]

        output = SchedulerOutput(
            scheduled_requests=requests,
            num_prefill_tokens=50,
            num_decode_tokens=2,
        )

        assert not output.is_empty
        assert output.num_scheduled_requests == 3
        assert output.num_prefill_tokens == 50
        assert output.num_decode_tokens == 2
        assert output.num_total_tokens == 52

    def test_scheduler_output_with_ignored(self):
        """测试带有被忽略请求的 SchedulerOutput"""
        requests = [
            ScheduledRequest(request_id="req-1", num_tokens=1),
        ]

        output = SchedulerOutput(
            scheduled_requests=requests,
            num_decode_tokens=1,
            ignored_requests=["req-2", "req-3"],
        )

        assert output.num_scheduled_requests == 1
        assert len(output.ignored_requests) == 2
        assert "req-2" in output.ignored_requests
        assert "req-3" in output.ignored_requests

    def test_scheduler_output_with_finished(self):
        """测试带有已完成请求的 SchedulerOutput"""
        output = SchedulerOutput(
            scheduled_requests=[],
            finished_request_ids=["req-1", "req-2"],
        )

        assert output.is_empty
        assert len(output.finished_request_ids) == 2
        assert "req-1" in output.finished_request_ids

    def test_scheduler_output_defaults(self):
        """测试 SchedulerOutput 默认值初始化"""
        output = SchedulerOutput(scheduled_requests=[])

        # 默认值应该被正确初始化
        assert output.ignored_requests == []
        assert output.finished_request_ids == []
        assert output.num_prefill_tokens == 0
        assert output.num_decode_tokens == 0


# ============================================================
# ModelRunner 输出数据结构测试
# ============================================================


class TestModelRunnerOutput:
    """测试 ModelRunner 输出数据结构"""

    def test_model_runner_output_creation(self):
        """测试 ModelRunnerOutput 创建"""
        output = ModelRunnerOutput(
            sampled_token_ids={"req-1": 100, "req-2": 200},
            logprobs={"req-1": -0.5, "req-2": -0.8},
        )

        assert output.num_requests == 2
        assert output.sampled_token_ids["req-1"] == 100
        assert output.sampled_token_ids["req-2"] == 200
        assert output.logprobs["req-1"] == -0.5
        assert output.logprobs["req-2"] == -0.8

    def test_model_runner_output_with_kv_cache(self):
        """测试带 KV Cache 的 ModelRunnerOutput"""
        kv_cache_1 = [
            (torch.randn(1, 8, 10, 64), torch.randn(1, 8, 10, 64)),
            (torch.randn(1, 8, 10, 64), torch.randn(1, 8, 10, 64)),
        ]

        kv_cache_2 = [
            (torch.randn(1, 8, 5, 64), torch.randn(1, 8, 5, 64)),
            (torch.randn(1, 8, 5, 64), torch.randn(1, 8, 5, 64)),
        ]

        output = ModelRunnerOutput(
            sampled_token_ids={"req-1": 100, "req-2": 200},
            logprobs={"req-1": -0.5, "req-2": -0.8},
            kv_caches={"req-1": kv_cache_1, "req-2": kv_cache_2},
        )

        assert output.num_requests == 2
        assert "req-1" in output.kv_caches
        assert "req-2" in output.kv_caches
        assert len(output.kv_caches["req-1"]) == 2
        assert len(output.kv_caches["req-2"]) == 2

    def test_model_runner_output_default_kv_cache(self):
        """测试默认 KV Cache 初始化"""
        output = ModelRunnerOutput(
            sampled_token_ids={"req-1": 100},
            logprobs={"req-1": -0.5},
        )

        assert output.kv_caches is not None
        assert output.kv_caches == {}

    def test_model_runner_output_empty(self):
        """测试空的 ModelRunnerOutput"""
        output = ModelRunnerOutput(
            sampled_token_ids={},
            logprobs={},
        )

        assert output.num_requests == 0
        assert output.sampled_token_ids == {}
        assert output.logprobs == {}


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
