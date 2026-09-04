"""测试 Scheduler 核心功能"""

import pytest
import torch

from minillm.core.model_runner_output import ModelRunnerOutput
from minillm.generation.request import GenerationRequest, RequestStatus
from minillm.scheduler import Scheduler, SchedulerConfig, SchedulingPolicy


@pytest.fixture
def scheduler_config():
    """默认调度器配置"""
    return SchedulerConfig(
        max_num_seqs=4,
        max_num_batched_tokens=128,
        max_model_len=2048,
        policy=SchedulingPolicy.FCFS,
        enable_paged_attention=False,  # 这些测试不需要 Paged Attention
    )


@pytest.fixture
def scheduler(scheduler_config):
    """创建调度器实例"""
    return Scheduler(scheduler_config)


def create_request(prompt_len: int, max_tokens: int = 10, priority: int = 0) -> GenerationRequest:
    """辅助函数：创建测试请求"""
    return GenerationRequest(
        prompt=f"Test prompt with {prompt_len} tokens",
        prompt_token_ids=torch.arange(prompt_len),
        max_tokens=max_tokens,
        priority=priority,
    )


# ============================================================================
# 基础功能测试
# ============================================================================


def test_scheduler_initialization(scheduler, scheduler_config):
    """测试调度器初始化"""
    assert scheduler.config == scheduler_config
    assert len(scheduler.waiting) == 0
    assert len(scheduler.running) == 0
    assert len(scheduler.finished) == 0


def test_add_single_request(scheduler):
    """测试添加单个请求"""
    request = create_request(prompt_len=10)
    scheduler.add_request(request)

    assert scheduler.num_waiting_requests() == 1
    assert scheduler.num_running_requests() == 0
    assert request.status == RequestStatus.WAITING


def test_add_multiple_requests(scheduler):
    """测试添加多个请求"""
    requests = [create_request(prompt_len=i * 5) for i in range(1, 4)]

    for req in requests:
        scheduler.add_request(req)

    assert scheduler.num_waiting_requests() == 3
    assert scheduler.num_running_requests() == 0


# ============================================================================
# 调度决策测试
# ============================================================================


def test_schedule_empty(scheduler):
    """测试空调度"""
    output = scheduler.schedule()

    assert output.is_empty
    assert output.num_scheduled_requests == 0
    assert output.num_prefill_tokens == 0
    assert output.num_decode_tokens == 0


def test_schedule_single_request(scheduler):
    """测试调度单个请求"""
    request = create_request(prompt_len=10)
    scheduler.add_request(request)

    output = scheduler.schedule()

    assert output.num_scheduled_requests == 1
    assert output.num_prefill_tokens == 10
    assert output.num_decode_tokens == 0
    assert scheduler.num_running_requests() == 1
    assert scheduler.num_waiting_requests() == 0


def test_schedule_multiple_requests(scheduler):
    """测试调度多个请求"""
    requests = [
        create_request(prompt_len=10),
        create_request(prompt_len=20),
        create_request(prompt_len=15),
    ]

    for req in requests:
        scheduler.add_request(req)

    output = scheduler.schedule()

    assert output.num_scheduled_requests == 3
    assert output.num_prefill_tokens == 45  # 10 + 20 + 15
    assert output.num_decode_tokens == 0
    assert scheduler.num_running_requests() == 3


def test_schedule_respects_max_num_seqs(scheduler):
    """测试最大序列数约束"""
    # 添加 5 个请求，但 max_num_seqs = 4
    requests = [create_request(prompt_len=10) for _ in range(5)]

    for req in requests:
        scheduler.add_request(req)

    output = scheduler.schedule()

    assert output.num_scheduled_requests == 4
    assert scheduler.num_running_requests() == 4
    assert scheduler.num_waiting_requests() == 1
    assert len(output.ignored_requests) == 1


def test_schedule_respects_max_batched_tokens(scheduler):
    """测试最大 token 数约束"""
    # max_num_batched_tokens = 128
    requests = [
        create_request(prompt_len=50),
        create_request(prompt_len=50),
        create_request(prompt_len=50),  # 总共 150 > 128
    ]

    for req in requests:
        scheduler.add_request(req)

    output = scheduler.schedule()

    # 只能调度前 2 个（100 tokens），第 3 个被忽略
    assert output.num_scheduled_requests == 2
    assert output.num_prefill_tokens == 100
    assert scheduler.num_waiting_requests() == 1


def test_schedule_decode_phase(scheduler):
    """测试 decode 阶段调度"""
    # 先添加并调度一个请求
    request = create_request(prompt_len=10, max_tokens=5)
    scheduler.add_request(request)
    output1 = scheduler.schedule()

    # 模拟 prefill 完成
    model_output = ModelRunnerOutput(
        sampled_token_ids={request.request_id: 100},
        logprobs={request.request_id: -0.5},
    )
    scheduler.update_from_output(output1, model_output)

    # 第二次调度应该处于 decode 阶段
    output2 = scheduler.schedule()

    assert output2.num_scheduled_requests == 1
    assert output2.num_prefill_tokens == 0
    assert output2.num_decode_tokens == 1  # Decode 阶段每次 1 token


def test_schedule_mixed_prefill_decode(scheduler):
    """测试混合 prefill + decode 调度"""
    # 添加第一个请求并开始生成
    req1 = create_request(prompt_len=10, max_tokens=5)
    scheduler.add_request(req1)
    output1 = scheduler.schedule()

    model_output1 = ModelRunnerOutput(
        sampled_token_ids={req1.request_id: 100},
        logprobs={req1.request_id: -0.5},
    )
    scheduler.update_from_output(output1, model_output1)

    # 添加第二个新请求
    req2 = create_request(prompt_len=20)
    scheduler.add_request(req2)

    # 调度：req1 decode + req2 prefill
    output2 = scheduler.schedule()

    assert output2.num_scheduled_requests == 2
    assert output2.num_prefill_tokens == 20
    assert output2.num_decode_tokens == 1


# ============================================================================
# 状态更新测试
# ============================================================================


def test_update_from_output_prefill(scheduler):
    """测试 prefill 阶段状态更新"""
    request = create_request(prompt_len=10)
    scheduler.add_request(request)
    sched_output = scheduler.schedule()

    # 模拟模型输出
    model_output = ModelRunnerOutput(
        sampled_token_ids={request.request_id: 100},
        logprobs={request.request_id: -0.5},
    )

    finished = scheduler.update_from_output(sched_output, model_output)

    assert len(finished) == 0  # 还未完成
    assert scheduler.num_running_requests() == 1

    # 检查 sequence 状态
    sequence = scheduler.get_sequence(request.request_id)
    assert sequence is not None
    assert sequence.num_computed_tokens == 10
    assert sequence.num_generated_tokens == 1  # prefill 完成后生成了第一个 token
    assert sequence.generated_token_ids == [100]


def test_update_from_output_decode(scheduler):
    """测试 decode 阶段状态更新"""
    request = create_request(prompt_len=10, max_tokens=3)
    scheduler.add_request(request)

    # Prefill
    output1 = scheduler.schedule()
    model_output1 = ModelRunnerOutput(
        sampled_token_ids={request.request_id: 100},
        logprobs={request.request_id: -0.5},
    )
    scheduler.update_from_output(output1, model_output1)

    # Decode 第 2 个 token
    output2 = scheduler.schedule()
    model_output2 = ModelRunnerOutput(
        sampled_token_ids={request.request_id: 101},
        logprobs={request.request_id: -0.3},
    )
    scheduler.update_from_output(output2, model_output2)

    sequence = scheduler.get_sequence(request.request_id)
    assert sequence.num_generated_tokens == 2
    assert sequence.generated_token_ids == [100, 101]


def test_finish_by_max_tokens(scheduler):
    """测试达到 max_tokens 完成"""
    request = create_request(prompt_len=5, max_tokens=2)
    scheduler.add_request(request)

    # Prefill
    output1 = scheduler.schedule()
    model_output1 = ModelRunnerOutput(
        sampled_token_ids={request.request_id: 100},
        logprobs={request.request_id: -0.5},
    )
    finished1 = scheduler.update_from_output(output1, model_output1)
    assert len(finished1) == 0

    # Decode 第 2 个 token（达到 max_tokens）
    output2 = scheduler.schedule()
    model_output2 = ModelRunnerOutput(
        sampled_token_ids={request.request_id: 101},
        logprobs={request.request_id: -0.3},
    )
    finished2 = scheduler.update_from_output(output2, model_output2)

    assert len(finished2) == 1
    sequence = finished2[0]
    assert sequence.finished
    assert sequence.finish_reason == "max_tokens"
    assert sequence.num_generated_tokens == 2
    assert scheduler.num_running_requests() == 0
    assert scheduler.num_finished_requests() == 1


def test_finish_by_stop_token(scheduler):
    """测试遇到 stop token 完成"""
    request = create_request(prompt_len=5, max_tokens=10)
    request.stop_tokens = [102]  # 设置停止 token

    scheduler.add_request(request)

    # Prefill
    output1 = scheduler.schedule()
    model_output1 = ModelRunnerOutput(
        sampled_token_ids={request.request_id: 100},
        logprobs={request.request_id: -0.5},
    )
    scheduler.update_from_output(output1, model_output1)

    # Decode：生成 stop token
    output2 = scheduler.schedule()
    model_output2 = ModelRunnerOutput(
        sampled_token_ids={request.request_id: 102},  # stop token
        logprobs={request.request_id: -0.3},
    )
    finished = scheduler.update_from_output(output2, model_output2)

    assert len(finished) == 1
    sequence = finished[0]
    assert sequence.finished
    assert sequence.finish_reason == "stop_token"
    assert sequence.generated_token_ids[-1] == 102


def test_finish_by_eos_token():
    """测试遇到 EOS token 完成"""
    # 创建带有 eos_token_id 的配置
    config = SchedulerConfig(
        max_num_seqs=4,
        max_num_batched_tokens=128,
        max_model_len=2048,
        eos_token_id=2,  # 设置 EOS token ID
        enable_paged_attention=False,
    )
    scheduler = Scheduler(config)

    request = create_request(prompt_len=5, max_tokens=10)
    scheduler.add_request(request)

    # Prefill
    output1 = scheduler.schedule()
    model_output1 = ModelRunnerOutput(
        sampled_token_ids={request.request_id: 100},
        logprobs={request.request_id: -0.5},
    )
    scheduler.update_from_output(output1, model_output1)

    # Decode：生成 EOS token
    output2 = scheduler.schedule()
    model_output2 = ModelRunnerOutput(
        sampled_token_ids={request.request_id: 2},  # EOS token
        logprobs={request.request_id: -0.3},
    )
    finished = scheduler.update_from_output(output2, model_output2)

    assert len(finished) == 1
    sequence = finished[0]
    assert sequence.finished
    assert sequence.finish_reason == "eos"
    assert sequence.generated_token_ids[-1] == 2


def test_eos_token_priority_over_max_tokens():
    """测试 EOS token 优先于 max_tokens"""
    # 创建带有 eos_token_id 的配置
    config = SchedulerConfig(
        max_num_seqs=4,
        max_num_batched_tokens=128,
        max_model_len=2048,
        eos_token_id=2,
        enable_paged_attention=False,
    )
    scheduler = Scheduler(config)

    # 设置 max_tokens=2，但第一个 token 就是 EOS
    request = create_request(prompt_len=5, max_tokens=2)
    scheduler.add_request(request)

    # Prefill 阶段就生成 EOS token
    output1 = scheduler.schedule()
    model_output1 = ModelRunnerOutput(
        sampled_token_ids={request.request_id: 2},  # 第一个 token 就是 EOS
        logprobs={request.request_id: -0.5},
    )
    finished = scheduler.update_from_output(output1, model_output1)

    # 应该因为 EOS 而结束，而不是 max_tokens
    assert len(finished) == 1
    sequence = finished[0]
    assert sequence.finished
    assert sequence.finish_reason == "eos"  # 不是 "max_tokens"
    assert sequence.num_generated_tokens == 1


# ============================================================================
# FCFS vs Priority 调度测试
# ============================================================================


def test_fcfs_scheduling():
    """测试 FCFS 调度策略"""
    config = SchedulerConfig(
        max_num_seqs=2,
        max_num_batched_tokens=128,
        policy=SchedulingPolicy.FCFS,
        enable_paged_attention=False,
    )
    scheduler = Scheduler(config)

    req1 = create_request(prompt_len=10, priority=2)
    req2 = create_request(prompt_len=10, priority=1)

    scheduler.add_request(req1)
    scheduler.add_request(req2)

    output = scheduler.schedule()

    # FCFS：先到先服务，忽略优先级
    assert output.scheduled_requests[0].request_id == req1.request_id
    assert output.scheduled_requests[1].request_id == req2.request_id


def test_priority_scheduling():
    """测试优先级调度策略"""
    config = SchedulerConfig(
        max_num_seqs=2,
        max_num_batched_tokens=128,
        policy=SchedulingPolicy.PRIORITY,
        enable_paged_attention=False,
    )
    scheduler = Scheduler(config)

    req1 = create_request(prompt_len=10, priority=2)
    req2 = create_request(prompt_len=10, priority=1)

    scheduler.add_request(req1)
    scheduler.add_request(req2)

    output = scheduler.schedule()

    # Priority：优先级高的先服务（数字小 = 优先级高）
    assert output.scheduled_requests[0].request_id == req2.request_id
    assert output.scheduled_requests[1].request_id == req1.request_id


# ============================================================================
# 辅助方法测试
# ============================================================================


def test_has_unfinished_requests(scheduler):
    """测试 has_unfinished_requests"""
    assert not scheduler.has_unfinished_requests()

    request = create_request(prompt_len=10, max_tokens=1)
    scheduler.add_request(request)
    assert scheduler.has_unfinished_requests()

    # 完成请求
    output = scheduler.schedule()
    model_output = ModelRunnerOutput(
        sampled_token_ids={request.request_id: 100},
        logprobs={request.request_id: -0.5},
    )
    scheduler.update_from_output(output, model_output)

    assert not scheduler.has_unfinished_requests()


def test_abort_request_in_waiting(scheduler):
    """测试中止等待中的请求"""
    request = create_request(prompt_len=10)
    scheduler.add_request(request)

    assert scheduler.num_waiting_requests() == 1

    scheduler.abort_request(request.request_id)

    assert scheduler.num_waiting_requests() == 0
    assert scheduler.num_finished_requests() == 0


def test_abort_request_in_running(scheduler):
    """测试中止运行中的请求"""
    request = create_request(prompt_len=10)
    scheduler.add_request(request)
    scheduler.schedule()

    assert scheduler.num_running_requests() == 1

    scheduler.abort_request(request.request_id)

    assert scheduler.num_running_requests() == 0
    assert scheduler.num_finished_requests() == 1

    sequence = scheduler.get_sequence(request.request_id)
    assert sequence.finish_reason == "aborted"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
