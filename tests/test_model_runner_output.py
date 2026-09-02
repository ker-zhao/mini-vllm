"""测试 ModelRunner 输出数据结构"""

import pytest
import torch

from minillm.core.model_runner_output import ModelRunnerOutput


def test_model_runner_output_creation():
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


def test_model_runner_output_with_kv_cache():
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


def test_model_runner_output_default_kv_cache():
    """测试默认 KV Cache 初始化"""
    output = ModelRunnerOutput(
        sampled_token_ids={"req-1": 100},
        logprobs={"req-1": -0.5},
    )

    assert output.kv_caches is not None
    assert output.kv_caches == {}


def test_model_runner_output_empty():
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
