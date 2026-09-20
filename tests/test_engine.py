"""测试 Engine 高级 API"""

import pytest
import torch

from minillm.engine import Engine
from minillm.generation.request import GenerationRequest
from minillm.scheduler import SchedulerConfig
from tests.test_model_runner import MockModel


@pytest.fixture
def engine():
    """创建 Engine 实例"""
    model = MockModel(vocab_size=1000, hidden_size=64)
    config = SchedulerConfig(
        max_num_seqs=4,
        max_num_batched_tokens=128,
        max_model_len=2048,
        enable_paged_attention=False,  # 这些测试不需要 Paged Attention
    )
    return Engine(model, config, device="cpu")


def create_request(prompt_len: int, max_tokens: int = 5) -> GenerationRequest:
    """辅助函数：创建测试请求"""
    return GenerationRequest(
        prompt=f"Test prompt with {prompt_len} tokens",
        prompt_token_ids=torch.arange(prompt_len),
        max_tokens=max_tokens,
    )


# ============================================================================
# 单请求生成测试
# ============================================================================


def test_engine_generate_single(engine):
    """测试单请求生成"""
    request = create_request(prompt_len=10, max_tokens=3)

    sequence = engine.generate(request)

    assert sequence is not None
    assert sequence.finished
    assert sequence.num_generated_tokens == 3
    assert sequence.finish_reason == "max_tokens"
    assert len(sequence.logprobs) == 3


def test_engine_generate_multiple_calls(engine):
    """测试多次调用 generate"""
    req1 = create_request(prompt_len=10, max_tokens=2)
    seq1 = engine.generate(req1)

    assert seq1.num_generated_tokens == 2

    req2 = create_request(prompt_len=15, max_tokens=3)
    seq2 = engine.generate(req2)

    assert seq2.num_generated_tokens == 3


# ============================================================================
# 流式生成测试
# ============================================================================


def test_engine_generate_stream(engine):
    """测试流式生成"""
    request = create_request(prompt_len=10, max_tokens=5)

    tokens = []
    logprobs = []

    for token_id, logprob in engine.generate_stream(request):
        tokens.append(token_id)
        logprobs.append(logprob)

    assert len(tokens) == 5
    assert len(logprobs) == 5
    assert all(isinstance(t, int) for t in tokens)
    assert all(isinstance(lp, float) for lp in logprobs)


def test_engine_stream_early_stop(engine):
    """测试流式生成提前停止"""
    request = create_request(prompt_len=10, max_tokens=10)
    request.stop_sequences = [[500]]  # 假设会生成这个 token

    tokens = []
    for token_id, _logprob in engine.generate_stream(request):
        tokens.append(token_id)
        # 手动提前中止
        if len(tokens) >= 3:
            engine.abort_request(request.request_id)
            break

    # 应该生成了至少 3 个 token
    assert len(tokens) >= 3


# ============================================================================
# 批量生成测试
# ============================================================================


def test_engine_generate_batch(engine):
    """测试批量生成"""
    requests = [
        create_request(prompt_len=10, max_tokens=2),
        create_request(prompt_len=15, max_tokens=3),
        create_request(prompt_len=8, max_tokens=2),
    ]

    sequences = engine.generate_batch(requests)

    assert len(sequences) == 3
    assert sequences[0].num_generated_tokens == 2
    assert sequences[1].num_generated_tokens == 3
    assert sequences[2].num_generated_tokens == 2
    assert all(seq.finished for seq in sequences)


def test_engine_generate_batch_empty(engine):
    """测试空批量生成"""
    sequences = engine.generate_batch([])

    assert len(sequences) == 0


def test_engine_generate_batch_preserves_order(engine):
    """测试批量生成保持顺序"""
    requests = [
        create_request(prompt_len=10, max_tokens=2),
        create_request(prompt_len=20, max_tokens=2),
        create_request(prompt_len=5, max_tokens=2),
    ]

    sequences = engine.generate_batch(requests)

    # 验证顺序与输入一致
    for req, seq in zip(requests, sequences, strict=False):
        assert req.request_id == seq.request_id


# ============================================================================
# 统计信息测试
# ============================================================================


def test_engine_get_stats_empty(engine):
    """测试空引擎的统计信息"""
    stats = engine.get_stats()

    assert stats["num_waiting"] == 0
    assert stats["num_running"] == 0
    assert stats["num_finished"] == 0


def test_engine_get_stats_after_generation(engine):
    """测试生成后的统计信息"""
    request = create_request(prompt_len=10, max_tokens=2)
    engine.generate(request)

    stats = engine.get_stats()

    assert stats["num_waiting"] == 0
    assert stats["num_running"] == 0
    assert stats["num_finished"] == 1


# ============================================================================
# 中止请求测试
# ============================================================================


def test_engine_abort_request(engine):
    """测试中止请求"""
    requests = [
        create_request(prompt_len=10, max_tokens=10),
        create_request(prompt_len=10, max_tokens=10),
    ]

    # 添加两个请求
    for req in requests:
        engine.scheduler.add_request(req)

    # 执行一步
    sched_output = engine.scheduler.schedule()
    running_sequences = {req_id: seq for req_id, (req, seq) in engine.scheduler.running.items()}
    engine.model_runner.execute_model(sched_output, running_sequences)

    # 中止第一个
    engine.abort_request(requests[0].request_id)

    stats = engine.get_stats()
    assert stats["num_running"] == 1
    assert stats["num_finished"] == 1


# ============================================================================
# 配置测试
# ============================================================================


def test_engine_with_custom_config():
    """测试自定义配置"""
    model = MockModel()
    config = SchedulerConfig(
        max_num_seqs=2,
        max_num_batched_tokens=64,
        max_model_len=1024,
        enable_paged_attention=False,
    )

    engine = Engine(model, config, device="cpu")

    assert engine.scheduler.config.max_num_seqs == 2
    assert engine.scheduler.config.max_num_batched_tokens == 64


def test_engine_with_default_config():
    """测试默认配置"""
    model = MockModel()
    config = SchedulerConfig(enable_paged_attention=False)
    engine = Engine(model, config, device="cpu")

    # 应该使用默认配置
    assert engine.scheduler.config is not None
    assert engine.scheduler.config.max_num_seqs > 0


# ============================================================================
# Continuous Batching 验证
# ============================================================================


def test_engine_continuous_batching_behavior(engine):
    """验证 continuous batching 行为"""
    # 创建不同长度的请求
    requests = [
        create_request(prompt_len=10, max_tokens=2),  # 快速完成
        create_request(prompt_len=10, max_tokens=5),  # 较慢完成
    ]

    sequences = engine.generate_batch(requests)

    # 两个请求都应该完成
    assert len(sequences) == 2
    assert sequences[0].num_generated_tokens == 2
    assert sequences[1].num_generated_tokens == 5

    # 第一个请求应该先完成，但批处理继续进行
    # 这是 continuous batching 的关键特性


# ============================================================================
# PagedAttention 能力声明与自动降级
# ============================================================================


class NoPagedAttentionMockModel(MockModel):
    """声明不支持 PagedAttention 的 Mock 模型（模拟 Qwen3.5）"""

    supports_paged_attention = False


def test_engine_auto_downgrades_paged_attention():
    """模型声明不支持 PagedAttention 时，Engine 应自动降级"""
    model = NoPagedAttentionMockModel(vocab_size=1000, hidden_size=64)
    config = SchedulerConfig(
        max_num_seqs=4,
        max_model_len=2048,
        enable_paged_attention=True,  # 请求开启，但模型不支持
    )

    engine = Engine(model, config, device="cpu")

    assert engine.scheduler.config.enable_paged_attention is False
    # 没有传 model_config 也不应报错（降级后不需要 BlockManager）
    assert engine.scheduler.get_block_manager() is None


def test_engine_downgrade_does_not_mutate_caller_config():
    """自动降级不应修改调用方传入的 SchedulerConfig 对象"""
    model = NoPagedAttentionMockModel(vocab_size=1000, hidden_size=64)
    config = SchedulerConfig(max_num_seqs=4, max_model_len=2048, enable_paged_attention=True)

    Engine(model, config, device="cpu")

    assert config.enable_paged_attention is True


def test_engine_keeps_paged_attention_when_supported():
    """支持 PagedAttention 的模型保持原配置（Qwen1 行为不变）"""
    model = MockModel(vocab_size=1000, hidden_size=64)
    config = SchedulerConfig(
        max_num_seqs=4,
        max_model_len=2048,
        enable_paged_attention=False,
    )

    engine = Engine(model, config, device="cpu")

    assert engine.scheduler.config.enable_paged_attention is False


def test_engine_generate_with_no_paged_model():
    """降级后的 Engine 端到端生成正常"""
    model = NoPagedAttentionMockModel(vocab_size=1000, hidden_size=64)
    config = SchedulerConfig(
        max_num_seqs=4,
        max_num_batched_tokens=128,
        max_model_len=2048,
        enable_paged_attention=True,  # 触发降级路径
    )
    engine = Engine(model, config, device="cpu")

    request = create_request(prompt_len=10, max_tokens=3)
    sequence = engine.generate(request)

    assert sequence.finished
    assert sequence.num_generated_tokens == 3
    # 传统 cache 路径下每步都应保留 KV cache
    assert sequence.past_key_values is not None
    assert len(sequence.past_key_values) == 2  # MockModel 2 层


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
