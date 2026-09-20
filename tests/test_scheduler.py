"""
Scheduler 测试

包含：
1. Scheduler 核心功能单元测试（不依赖 ModelRunner）
2. Scheduler 和 ModelRunner 集成测试

合并自：
- test_scheduler.py（单元测试）
- test_scheduler_integration.py（集成测试）
"""

import pytest
import torch

from minillm.core import ModelRunner
from minillm.core.model_runner_output import ModelRunnerOutput
from minillm.generation.request import GenerationRequest, RequestStatus
from minillm.scheduler import Scheduler, SchedulerConfig, SchedulingPolicy

# ============================================================================
# Fixtures
# ============================================================================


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


@pytest.fixture
def mock_model():
    """创建 mock 模型（用于集成测试）"""
    from tests.test_model_runner import MockModel

    return MockModel(vocab_size=1000, hidden_size=64)


@pytest.fixture
def model_runner(mock_model):
    """创建 ModelRunner（用于集成测试）"""
    return ModelRunner(mock_model, device="cpu")


def create_request(
    prompt_len: int, max_tokens: int = 10, priority: int = 0, temperature: float = 1.0
) -> GenerationRequest:
    """辅助函数：创建测试请求"""
    return GenerationRequest(
        prompt=f"Test prompt with {prompt_len} tokens",
        prompt_token_ids=torch.arange(prompt_len),
        max_tokens=max_tokens,
        priority=priority,
        temperature=temperature,
    )


# ============================================================================
# 单元测试：基础功能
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
    """测试遇到 stop 序列完成（命中的 token 会被剥离）"""
    request = create_request(prompt_len=5, max_tokens=10)
    request.stop_sequences = [[102]]  # 设置停止序列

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
    # stop token 被模型生成了：计入生成统计……
    assert sequence.stop_token_len == 1
    assert sequence.num_generated_tokens == 2
    assert sequence.generated_token_ids == [100, 102]
    # ……但不进入文本输出
    assert sequence.output_token_ids == [100]
    assert sequence.num_output_tokens == 1


def test_finish_by_multitoken_stop_sequence(scheduler):
    """多 token 的停止序列必须整体匹配，不能命中其中任意一个就停"""
    request = create_request(prompt_len=5, max_tokens=10)
    # 停止序列 "Human:" -> [33975, 25]
    request.stop_sequences = [[33975, 25]]

    scheduler.add_request(request)

    # Prefill
    output1 = scheduler.schedule()
    scheduler.update_from_output(
        output1,
        ModelRunnerOutput(
            sampled_token_ids={request.request_id: 100},
            logprobs={request.request_id: -0.5},
        ),
    )

    # Decode 1：只生成了序列的第一个 token，不应停止
    output2 = scheduler.schedule()
    finished = scheduler.update_from_output(
        output2,
        ModelRunnerOutput(
            sampled_token_ids={request.request_id: 33975},
            logprobs={request.request_id: -0.4},
        ),
    )
    assert finished == []
    assert scheduler.num_finished_requests() == 0

    # Decode 2：补齐整个序列，此时才停止
    output3 = scheduler.schedule()
    finished = scheduler.update_from_output(
        output3,
        ModelRunnerOutput(
            sampled_token_ids={request.request_id: 25},
            logprobs={request.request_id: -0.3},
        ),
    )

    assert len(finished) == 1
    sequence = finished[0]
    assert sequence.finish_reason == "stop_token"
    # 整个停止序列计入生成统计，但整个从文本输出中排除
    assert sequence.stop_token_len == 2
    assert sequence.num_generated_tokens == 3
    assert sequence.output_token_ids == [100]


def test_stop_sequence_takes_longest_match(scheduler):
    """多个停止序列同时命中时取最长匹配，避免短序列抢先截断"""
    request = create_request(prompt_len=5, max_tokens=10)
    # [7] 与 [7, 8] 都能匹配尾部，应取更长的 [7, 8]
    request.stop_sequences = [[7], [7, 8]]

    scheduler.add_request(request)

    output1 = scheduler.schedule()
    scheduler.update_from_output(
        output1,
        ModelRunnerOutput(
            sampled_token_ids={request.request_id: 100},
            logprobs={request.request_id: -0.5},
        ),
    )

    # 尾部为 [..., 7]，此时最短匹配 [7] 已命中
    output2 = scheduler.schedule()
    scheduler.update_from_output(
        output2,
        ModelRunnerOutput(
            sampled_token_ids={request.request_id: 7},
            logprobs={request.request_id: -0.4},
        ),
    )

    assert scheduler.num_finished_requests() == 1


def test_stop_sequence_partial_match_does_not_stop(scheduler):
    """尾部只是停止序列的一部分时不应停止"""
    request = create_request(prompt_len=5, max_tokens=10)
    request.stop_sequences = [[10, 20, 30]]

    scheduler.add_request(request)

    output1 = scheduler.schedule()
    scheduler.update_from_output(
        output1,
        ModelRunnerOutput(
            sampled_token_ids={request.request_id: 100},
            logprobs={request.request_id: -0.5},
        ),
    )

    # 连续生成 [10, 20]，是停止序列的前缀但不是完整匹配
    for token in (10, 20):
        output = scheduler.schedule()
        finished = scheduler.update_from_output(
            output,
            ModelRunnerOutput(
                sampled_token_ids={request.request_id: token},
                logprobs={request.request_id: -0.4},
            ),
        )
        assert finished == []

    assert scheduler.num_finished_requests() == 0


def test_stop_sequence_can_be_skipped_by_divergent_token(scheduler):
    """前缀匹配后又生成别的 token，之后仍能正常命中停止序列"""
    request = create_request(prompt_len=5, max_tokens=10)
    request.stop_sequences = [[10, 20]]

    scheduler.add_request(request)

    output1 = scheduler.schedule()
    scheduler.update_from_output(
        output1,
        ModelRunnerOutput(
            sampled_token_ids={request.request_id: 100},
            logprobs={request.request_id: -0.5},
        ),
    )

    # 生成 10（前缀）后转向 99，不该停止
    for token in (10, 99):
        output = scheduler.schedule()
        finished = scheduler.update_from_output(
            output,
            ModelRunnerOutput(
                sampled_token_ids={request.request_id: token},
                logprobs={request.request_id: -0.4},
            ),
        )
        assert finished == []

    # 再生成 10, 20 完整序列，此时停止，且只剥离最后两个
    output = scheduler.schedule()
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            sampled_token_ids={request.request_id: 10},
            logprobs={request.request_id: -0.4},
        ),
    )
    output = scheduler.schedule()
    finished = scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            sampled_token_ids={request.request_id: 20},
            logprobs={request.request_id: -0.3},
        ),
    )

    assert len(finished) == 1
    # 只有最后命中的 [10, 20] 被排除出文本输出，中间的 10 保留
    assert finished[0].generated_token_ids == [100, 10, 99, 10, 20]
    assert finished[0].output_token_ids == [100, 10, 99]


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
    """测试中止等待中的请求

    被中止的请求必须留下一个 finish_reason='aborted' 的序列：调用方
    （AsyncEngine）是靠 finished 里的序列来唤醒 Future / 流式生成器的，
    若只是把它从 waiting 队列里移除，调用方会永远阻塞。
    """
    request = create_request(prompt_len=10)
    scheduler.add_request(request)

    assert scheduler.num_waiting_requests() == 1

    scheduler.abort_request(request.request_id)

    assert scheduler.num_waiting_requests() == 0
    assert scheduler.num_finished_requests() == 1

    sequence = scheduler.get_sequence(request.request_id)
    assert sequence is not None
    assert sequence.finish_reason == "aborted"
    assert sequence.generated_token_ids == []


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


# ============================================================================
# 集成测试：单请求端到端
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
# 集成测试：多请求并发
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
# 集成测试：Continuous Batching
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
# 集成测试：资源约束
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
# 集成测试：中止请求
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
# 集成测试：优先级调度
# ============================================================================


def test_priority_scheduling_integration():
    """测试优先级调度的集成"""
    from tests.test_model_runner import MockModel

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
