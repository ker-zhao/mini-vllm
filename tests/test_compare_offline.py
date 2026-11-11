"""离线基准负载和统计口径的轻量测试，不加载真实模型。"""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "compare_offline.py"
spec = importlib.util.spec_from_file_location("compare_offline", SCRIPT)
assert spec is not None and spec.loader is not None
compare_offline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare_offline)


def test_workload_is_reproducible_and_respects_bounds():
    workload = compare_offline.create_workload(5, 3, 7, seed=7)
    assert workload == compare_offline.create_workload(5, 3, 7, seed=7)
    assert workload != compare_offline.create_workload(5, 3, 7, seed=8)
    requests = compare_offline.validate_workload(workload, max_model_len=14)
    assert len(requests) == 5
    assert all(3 <= len(req["prompt_token_ids"]) <= 7 for req in requests)
    assert all(3 <= req["max_tokens"] <= 7 for req in requests)


def test_workload_rejects_oversized_context():
    workload = compare_offline.create_workload(1, 4, 4)
    with pytest.raises(ValueError, match="上下文长度"):
        compare_offline.validate_workload(workload, max_model_len=7)


def test_summary_uses_actual_generated_tokens():
    requests = [{"prompt_token_ids": [1, 2], "max_tokens": 3}]
    report = compare_offline.summarize(requests, [3], 0.5)
    assert report["input_tokens"] == 2
    assert report["output_tokens"] == 3
    assert report["output_tokens_per_second"] == 6.0
    with pytest.raises(ValueError, match="实际生成长度"):
        compare_offline.summarize(requests, [2], 0.5)


def test_default_workload_is_quick_profile():
    workload = compare_offline.create_workload()
    requests = compare_offline.validate_workload(workload, max_model_len=2048)
    assert len(requests) == 16
    assert all(128 <= len(req["prompt_token_ids"]) <= 512 for req in requests)
    assert all(128 <= req["max_tokens"] <= 512 for req in requests)
    assert sum(req["max_tokens"] for req in requests) == 4804


@pytest.mark.parametrize("count,min_length,max_length", [(0, 1, 3), (1, 0, 3), (1, 3, 2)])
def test_invalid_workload_parameters(count, min_length, max_length):
    with pytest.raises(ValueError):
        compare_offline.create_workload(count, min_length, max_length)
