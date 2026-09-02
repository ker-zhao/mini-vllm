"""测试增强的 GenerationRequest 和 RequestStatus"""

import time

import pytest
import torch

from minillm.generation.request import GenerationRequest, RequestStatus


def test_request_status_enum():
    """测试 RequestStatus 枚举"""
    assert RequestStatus.WAITING == "waiting"
    assert RequestStatus.RUNNING == "running"
    assert RequestStatus.FINISHED == "finished"
    assert RequestStatus.ABORTED == "aborted"


def test_request_default_values():
    """测试 Request 的默认值"""
    request = GenerationRequest(
        prompt="Hello",
        prompt_token_ids=torch.tensor([1, 2, 3]),
    )

    assert request.status == RequestStatus.WAITING
    assert request.priority == 0
    assert request.num_computed_tokens == 0
    assert request.arrival_time <= time.time()
    assert request.request_id is not None


def test_request_custom_values():
    """测试自定义 Request 参数"""
    arrival = time.time()
    request = GenerationRequest(
        prompt="Test",
        prompt_token_ids=torch.tensor([1, 2, 3, 4, 5]),
        max_tokens=50,
        temperature=0.7,
        status=RequestStatus.RUNNING,
        priority=5,
        num_computed_tokens=3,
        arrival_time=arrival,
        request_id="custom-id",
    )

    assert request.status == RequestStatus.RUNNING
    assert request.priority == 5
    assert request.num_computed_tokens == 3
    assert request.arrival_time == arrival
    assert request.request_id == "custom-id"


def test_request_num_prompt_tokens():
    """测试 num_prompt_tokens 属性"""
    request = GenerationRequest(
        prompt="Test",
        prompt_token_ids=torch.tensor([1, 2, 3, 4, 5]),
    )
    assert request.num_prompt_tokens == 5

    # None 情况
    request_none = GenerationRequest(prompt="Test", prompt_token_ids=None)
    assert request_none.num_prompt_tokens == 0


def test_request_is_prefill():
    """测试 is_prefill 属性"""
    request = GenerationRequest(
        prompt="Test",
        prompt_token_ids=torch.tensor([1, 2, 3, 4, 5]),
        num_computed_tokens=0,
    )
    assert request.is_prefill is True

    request.num_computed_tokens = 3
    assert request.is_prefill is True

    request.num_computed_tokens = 5
    assert request.is_prefill is False

    request.num_computed_tokens = 7  # 已经在生成阶段
    assert request.is_prefill is False


def test_request_comparison_priority():
    """测试请求优先级比较"""
    req1 = GenerationRequest(
        prompt="Test1",
        prompt_token_ids=torch.tensor([1, 2]),
        priority=1,
        arrival_time=100.0,
    )

    req2 = GenerationRequest(
        prompt="Test2",
        prompt_token_ids=torch.tensor([3, 4]),
        priority=2,
        arrival_time=99.0,
    )

    # 优先级低的在前（数字小 = 优先级高）
    assert req1 < req2


def test_request_comparison_arrival_time():
    """测试相同优先级下按到达时间排序"""
    req1 = GenerationRequest(
        prompt="Test1",
        prompt_token_ids=torch.tensor([1, 2]),
        priority=1,
        arrival_time=100.0,
    )

    req2 = GenerationRequest(
        prompt="Test2",
        prompt_token_ids=torch.tensor([3, 4]),
        priority=1,
        arrival_time=101.0,
    )

    # 相同优先级，到达时间早的在前
    assert req1 < req2
    assert not (req2 < req1)


def test_request_in_priority_queue():
    """测试 Request 在优先队列中的行为"""
    import heapq

    requests = [
        GenerationRequest(
            prompt=f"Test{i}",
            prompt_token_ids=torch.tensor([i]),
            priority=priority,
            arrival_time=arrival,
        )
        for i, (priority, arrival) in enumerate([(2, 100), (1, 102), (1, 101), (3, 99)])
    ]

    heap = []
    for req in requests:
        heapq.heappush(heap, req)

    # 弹出顺序应该是: (1, 101), (1, 102), (2, 100), (3, 99)
    first = heapq.heappop(heap)
    assert first.priority == 1
    assert first.arrival_time == 101.0

    second = heapq.heappop(heap)
    assert second.priority == 1
    assert second.arrival_time == 102.0

    third = heapq.heappop(heap)
    assert third.priority == 2

    fourth = heapq.heappop(heap)
    assert fourth.priority == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
