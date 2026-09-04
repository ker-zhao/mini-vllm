"""Scheduler 和 ModelRunner 集成测试"""

import pytest
import torch

from minillm.core import ModelRunner
from minillm.generation.request import GenerationRequest
from minillm.scheduler import Scheduler, SchedulerConfig, SchedulingPolicy
from tests.test_model_runner import MockModel


@pytest.fixture
def mock_model():
    """创建 mock 模型"""
    return MockModel(vocab_size=1000, hidden_size=64)


@pytest.fixture
def scheduler():
    """创建调度器"""
    config = SchedulerConfig(
        max_num_seqs=4,
        max_num_batched_tokens=128,
        max_model_len=2048,
        policy=SchedulingPolicy.FCFS,
        enable_paged_attention=False,  # 这些测试不需要 Paged Attention
    )
    return Scheduler(config)


@pytest.fixture
def model_runner(mock_model):
    """创建 ModelRunner"""
    return ModelRunner(mock_model, device="cpu")


def create_request(prompt_len: int, max_tokens: int = 5) -> GenerationRequest:
    """辅助函数：创建测试请求"""
    return GenerationRequest(
        prompt=f"Test prompt with {prompt_len} tokens",
        prompt_token_ids=torch.arange(prompt_len),
        max_tokens=max_tokens,
        temperature=1.0,
    )


# ============================================================================
# 单请求端到端测试
# ============================================================================


def test_single_request_end_to_end(scheduler, model_runner):
    """测试单个请求的完整生成流程"""
    # 1. 添加请求
    request = create_request(prompt_len=10, max_tokens=3)
    scheduler.add_request(request)

    assert scheduler.num_waiting_requests() == 1

    generated_tokens = []

    # 2. 生成循环
    while scheduler.has_unfinished_requests():
        # 调度
        sched_output = scheduler.schedule()

        if sched_output.is_empty:
            break

        # 准备 running_sequences
        running_sequences = {req_id: seq for req_id, (req, seq) in scheduler.running.items()}

        # 执行模型
        model_output = model_runner.execute_model(sched_output, running_sequences)

        # 更新状态
        finished = scheduler.update_from_output(sched_output, model_output)

        # 记录生成的 token
        if request.request_id in model_output.sampled_token_ids:
            token_id = model_output.sampled_token_ids[request.request_id]
            generated_tokens.append(token_id)

        # 如果完成，验证结果
        if finished:
            assert len(finished) == 1
            sequence = finished[0]
            assert sequence.finished
            assert sequence.finish_reason == "max_tokens"
            assert sequence.num_generated_tokens == 3
            break

    # 验证最终状态
    assert scheduler.num_finished_requests() == 1
    assert scheduler.num_running_requests() == 0
    assert len(generated_tokens) == 3


# ============================================================================
# 多请求并发测试
# ============================================================================


def test_multiple_requests_concurrent(scheduler, model_runner):
    """测试多个请求并发处理"""
    # 添加 3 个请求
    requests = [
        create_request(prompt_len=10, max_tokens=2),
        create_request(prompt_len=15, max_tokens=2),
        create_request(prompt_len=8, max_tokens=2),
    ]

    for req in requests:
        scheduler.add_request(req)

    assert scheduler.num_waiting_requests() == 3

    step = 0
    max_steps = 20

    # 生成循环
    while scheduler.has_unfinished_requests() and step < max_steps:
        step += 1

        sched_output = scheduler.schedule()
        if sched_output.is_empty:
            break

        running_sequences = {req_id: seq for req_id, (req, seq) in scheduler.running.items()}

        model_output = model_runner.execute_model(sched_output, running_sequences)
        scheduler.update_from_output(sched_output, model_output)

    # 验证所有请求都完成
    assert scheduler.num_finished_requests() == 3
    assert scheduler.num_running_requests() == 0

    # 验证每个序列
    for req in requests:
        seq = scheduler.get_sequence(req.request_id)
        assert seq is not None
        assert seq.finished
        assert seq.num_generated_tokens == 2


# ============================================================================
# Continuous Batching 测试
# ============================================================================


def test_continuous_batching_add_during_generation(scheduler, model_runner):
    """测试生成过程中动态添加请求"""
    # 添加第一个请求
    req1 = create_request(prompt_len=10, max_tokens=5)
    scheduler.add_request(req1)

    step = 0

    # 第一步：调度 req1
    sched_output = scheduler.schedule()
    running_sequences = {req_id: seq for req_id, (req, seq) in scheduler.running.items()}
    model_output = model_runner.execute_model(sched_output, running_sequences)
    scheduler.update_from_output(sched_output, model_output)

    assert scheduler.num_running_requests() == 1

    # 第二步：在 req1 生成过程中添加 req2
    req2 = create_request(prompt_len=15, max_tokens=3)
    scheduler.add_request(req2)

    sched_output = scheduler.schedule()
    assert sched_output.num_scheduled_requests == 2  # req1 decode + req2 prefill
    assert sched_output.num_decode_tokens == 1
    assert sched_output.num_prefill_tokens == 15

    running_sequences = {req_id: seq for req_id, (req, seq) in scheduler.running.items()}
    model_output = model_runner.execute_model(sched_output, running_sequences)
    scheduler.update_from_output(sched_output, model_output)

    assert scheduler.num_running_requests() == 2

    # 继续生成直到完成
    max_steps = 20
    while scheduler.has_unfinished_requests() and step < max_steps:
        step += 1
        sched_output = scheduler.schedule()
        if sched_output.is_empty:
            break

        running_sequences = {req_id: seq for req_id, (req, seq) in scheduler.running.items()}
        model_output = model_runner.execute_model(sched_output, running_sequences)
        scheduler.update_from_output(sched_output, model_output)

    # 验证两个请求都完成
    assert scheduler.num_finished_requests() == 2


def test_continuous_batching_staggered_completion(scheduler, model_runner):
    """测试请求交错完成（不同的 max_tokens）"""
    # 添加 3 个请求，不同的 max_tokens
    requests = [
        create_request(prompt_len=10, max_tokens=2),  # 最快完成
        create_request(prompt_len=10, max_tokens=4),
        create_request(prompt_len=10, max_tokens=6),  # 最慢完成
    ]

    for req in requests:
        scheduler.add_request(req)

    finished_order = []
    step = 0
    max_steps = 30

    # 生成循环
    while scheduler.has_unfinished_requests() and step < max_steps:
        step += 1

        sched_output = scheduler.schedule()
        if sched_output.is_empty:
            break

        running_sequences = {req_id: seq for req_id, (req, seq) in scheduler.running.items()}
        model_output = model_runner.execute_model(sched_output, running_sequences)
        finished = scheduler.update_from_output(sched_output, model_output)

        # 记录完成顺序
        for seq in finished:
            finished_order.append(seq.request_id)

    # 验证完成
    assert len(finished_order) == 3
    assert scheduler.num_finished_requests() == 3

    # 验证完成顺序（应该按 max_tokens 从小到大）
    assert finished_order[0] == requests[0].request_id
    assert finished_order[1] == requests[1].request_id
    assert finished_order[2] == requests[2].request_id


# ============================================================================
# 资源约束测试
# ============================================================================


def test_resource_constraint_max_seqs(scheduler, model_runner):
    """测试 max_num_seqs 约束下的调度"""
    # max_num_seqs = 4，添加 6 个请求
    requests = [create_request(prompt_len=10, max_tokens=2) for _ in range(6)]

    for req in requests:
        scheduler.add_request(req)

    # 第一次调度：最多 4 个
    sched_output = scheduler.schedule()
    assert sched_output.num_scheduled_requests == 4
    assert scheduler.num_running_requests() == 4
    assert scheduler.num_waiting_requests() == 2

    # 执行一步
    running_sequences = {req_id: seq for req_id, (req, seq) in scheduler.running.items()}
    model_output = model_runner.execute_model(sched_output, running_sequences)
    scheduler.update_from_output(sched_output, model_output)

    # 第二次调度：仍然是 4 个在运行
    sched_output = scheduler.schedule()
    assert sched_output.num_scheduled_requests == 4


def test_resource_constraint_max_tokens(scheduler, model_runner):
    """测试 max_num_batched_tokens 约束"""
    # max_num_batched_tokens = 128
    # 添加请求，总 token 数超过限制
    requests = [
        create_request(prompt_len=60, max_tokens=2),
        create_request(prompt_len=60, max_tokens=2),
        create_request(prompt_len=60, max_tokens=2),  # 总共 180 > 128
    ]

    for req in requests:
        scheduler.add_request(req)

    # 第一次调度：只能调度前 2 个（120 tokens）
    sched_output = scheduler.schedule()
    assert sched_output.num_scheduled_requests == 2
    assert sched_output.num_prefill_tokens == 120
    assert scheduler.num_waiting_requests() == 1


# ============================================================================
# 中止请求测试
# ============================================================================


def test_abort_request_during_generation(scheduler, model_runner):
    """测试生成过程中中止请求"""
    requests = [
        create_request(prompt_len=10, max_tokens=5),
        create_request(prompt_len=10, max_tokens=5),
    ]

    for req in requests:
        scheduler.add_request(req)

    # 第一步
    sched_output = scheduler.schedule()
    running_sequences = {req_id: seq for req_id, (req, seq) in scheduler.running.items()}
    model_output = model_runner.execute_model(sched_output, running_sequences)
    scheduler.update_from_output(sched_output, model_output)

    assert scheduler.num_running_requests() == 2

    # 中止第一个请求
    scheduler.abort_request(requests[0].request_id)

    assert scheduler.num_running_requests() == 1
    assert scheduler.num_finished_requests() == 1

    # 继续生成第二个请求
    step = 0
    max_steps = 20
    while scheduler.has_unfinished_requests() and step < max_steps:
        step += 1
        sched_output = scheduler.schedule()
        if sched_output.is_empty:
            break

        running_sequences = {req_id: seq for req_id, (req, seq) in scheduler.running.items()}
        model_output = model_runner.execute_model(sched_output, running_sequences)
        scheduler.update_from_output(sched_output, model_output)

    # 验证
    assert scheduler.num_finished_requests() == 2

    seq1 = scheduler.get_sequence(requests[0].request_id)
    assert seq1.finish_reason == "aborted"

    seq2 = scheduler.get_sequence(requests[1].request_id)
    assert seq2.finish_reason == "max_tokens"


# ============================================================================
# 优先级调度测试
# ============================================================================


def test_priority_scheduling_integration():
    """测试优先级调度的集成"""
    config = SchedulerConfig(
        max_num_seqs=2,
        max_num_batched_tokens=128,
        policy=SchedulingPolicy.PRIORITY,
        enable_paged_attention=False,
    )
    scheduler = Scheduler(config)
    ModelRunner(MockModel(), device="cpu")

    # 添加不同优先级的请求
    req_low = create_request(prompt_len=10, max_tokens=2)
    req_low.priority = 10

    req_high = create_request(prompt_len=10, max_tokens=2)
    req_high.priority = 1

    req_mid = create_request(prompt_len=10, max_tokens=2)
    req_mid.priority = 5

    # 按低->高->中的顺序添加
    scheduler.add_request(req_low)
    scheduler.add_request(req_high)
    scheduler.add_request(req_mid)

    # 调度：应该先调度高优先级和中优先级（max_num_seqs=2）
    sched_output = scheduler.schedule()
    assert sched_output.num_scheduled_requests == 2

    scheduled_ids = [sr.request_id for sr in sched_output.scheduled_requests]
    assert req_high.request_id in scheduled_ids
    assert req_mid.request_id in scheduled_ids
    assert req_low.request_id not in scheduled_ids


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
