"""测试 Scheduler 输出数据结构"""

import pytest

from minillm.scheduler.scheduler_output import ScheduledRequest, SchedulerOutput


def test_scheduled_request_creation():
    """测试 ScheduledRequest 创建"""
    req = ScheduledRequest(request_id="req-1", num_tokens=10)

    assert req.request_id == "req-1"
    assert req.num_tokens == 10


def test_scheduler_output_empty():
    """测试空的 SchedulerOutput"""
    output = SchedulerOutput(scheduled_requests=[])

    assert output.is_empty
    assert output.num_scheduled_requests == 0
    assert output.num_prefill_tokens == 0
    assert output.num_decode_tokens == 0
    assert output.num_total_tokens == 0
    assert len(output.ignored_requests) == 0
    assert len(output.finished_request_ids) == 0


def test_scheduler_output_with_requests():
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


def test_scheduler_output_with_ignored():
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


def test_scheduler_output_with_finished():
    """测试带有已完成请求的 SchedulerOutput"""
    output = SchedulerOutput(
        scheduled_requests=[],
        finished_request_ids=["req-1", "req-2"],
    )

    assert output.is_empty
    assert len(output.finished_request_ids) == 2
    assert "req-1" in output.finished_request_ids


def test_scheduler_output_defaults():
    """测试 SchedulerOutput 默认值初始化"""
    output = SchedulerOutput(scheduled_requests=[])

    # 默认值应该被正确初始化
    assert output.ignored_requests == []
    assert output.finished_request_ids == []
    assert output.num_prefill_tokens == 0
    assert output.num_decode_tokens == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
