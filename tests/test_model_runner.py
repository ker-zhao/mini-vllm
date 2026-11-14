"""测试 ModelRunner 批量执行功能"""

import pytest
import torch

from minivllm.model_runner import ModelRunner, ModelRunnerOutput
from minivllm.models.base_model import BaseModel
from minivllm.sampler import Sampler
from minivllm.scheduler import ScheduledRequest, SchedulerOutput
from minivllm.sequence import GenerationRequest, Sequence

# ============================================================================
# Mock Model for Testing
# ============================================================================


class MockModel(BaseModel):
    """用于测试的简单 Mock 模型"""

    def __init__(self, vocab_size: int = 1000, hidden_size: int = 64):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size

    def load_weights(self, weights_iterator):
        return set()

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = True,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]] | None]:
        """
        简单的前向传播：返回随机 logits

        Args:
            input_ids: [batch_size, seq_len]
            past_key_values: KV cache
            use_cache: 是否使用 cache

        Returns:
            (logits, new_past_key_values)
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        # 生成随机 logits
        logits = torch.randn(batch_size, seq_len, self.vocab_size, device=device)

        # 生成 dummy KV cache
        if use_cache:
            num_layers = 2
            num_heads = 4
            head_dim = self.hidden_size // num_heads

            if past_key_values is None:
                # 新的 cache
                past_key_values = [
                    (
                        torch.randn(batch_size, num_heads, seq_len, head_dim, device=device),
                        torch.randn(batch_size, num_heads, seq_len, head_dim, device=device),
                    )
                    for _ in range(num_layers)
                ]
            else:
                # 追加到现有 cache
                past_key_values = [
                    (
                        torch.cat(
                            [
                                k,
                                torch.randn(
                                    batch_size, num_heads, seq_len, head_dim, device=device
                                ),
                            ],
                            dim=2,
                        ),
                        torch.cat(
                            [
                                v,
                                torch.randn(
                                    batch_size, num_heads, seq_len, head_dim, device=device
                                ),
                            ],
                            dim=2,
                        ),
                    )
                    for k, v in past_key_values
                ]
        else:
            past_key_values = None

        return logits, past_key_values


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def mock_model():
    """创建 mock 模型"""
    return MockModel(vocab_size=1000, hidden_size=64)


@pytest.fixture
def model_runner(mock_model):
    """创建 ModelRunner"""
    return ModelRunner(mock_model, device="cpu")


def create_sequence(request_id: str, prompt_len: int, num_generated: int = 0) -> Sequence:
    """辅助函数：创建测试序列"""
    # 创建默认的 GenerationRequest
    request = GenerationRequest(
        prompt="test prompt",
        prompt_token_ids=torch.arange(prompt_len),
        max_tokens=100,
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        request_id=request_id,
    )

    sequence = Sequence(request=request)

    # 模拟已生成的 tokens
    for i in range(num_generated):
        sequence.add_token(100 + i, -0.5)
        sequence.num_computed_tokens += 1

    return sequence


# ============================================================================
# 基础功能测试
# ============================================================================


def test_model_runner_initialization(model_runner, mock_model):
    """测试 ModelRunner 初始化"""
    assert model_runner.model == mock_model
    assert model_runner.device == "cpu"
    assert model_runner.block_manager is None


def test_execute_empty(model_runner):
    """测试空调度的执行"""
    plan = SchedulerOutput(scheduled_requests=[])
    running_sequences = {}

    output = model_runner.execute(plan, running_sequences)

    assert isinstance(output, ModelRunnerOutput)
    assert len(output.sampled_token_ids) == 0
    assert len(output.sampled_token_ids) == 0
    assert len(output.logprobs) == 0


def test_execute_single_prefill(model_runner):
    """测试单个 prefill 请求"""
    # 创建序列
    seq = create_sequence("req-1", prompt_len=10, num_generated=0)

    # 创建调度输出
    plan = SchedulerOutput(
        scheduled_requests=[ScheduledRequest(request_id="req-1", num_new_tokens=10)],
        num_prefill_tokens=10,
    )

    running_sequences = {"req-1": seq}

    # 执行
    output = model_runner.execute(plan, running_sequences)

    # 验证
    assert len(output.sampled_token_ids) == 1
    assert "req-1" in output.sampled_token_ids
    assert "req-1" in output.logprobs
    assert isinstance(output.sampled_token_ids["req-1"], int)
    assert isinstance(output.logprobs["req-1"], float)


def test_execute_single_decode(model_runner):
    """测试单个 decode 请求"""
    # 创建已经完成 prefill 的序列
    seq = create_sequence("req-1", prompt_len=10, num_generated=1)
    seq.num_computed_tokens = 10  # prefill 已完成

    # 创建调度输出
    plan = SchedulerOutput(
        scheduled_requests=[ScheduledRequest(request_id="req-1", num_new_tokens=1)],
        num_decode_tokens=1,
    )

    running_sequences = {"req-1": seq}

    # 执行
    output = model_runner.execute(plan, running_sequences)

    # 验证
    assert len(output.sampled_token_ids) == 1
    assert "req-1" in output.sampled_token_ids
    assert "req-1" in output.logprobs


def test_execute_multiple_decode(model_runner):
    """测试多个 decode 请求"""
    # 创建多个序列
    seq1 = create_sequence("req-1", prompt_len=10, num_generated=1)
    seq1.num_computed_tokens = 10

    seq2 = create_sequence("req-2", prompt_len=15, num_generated=2)
    seq2.num_computed_tokens = 15

    seq3 = create_sequence("req-3", prompt_len=8, num_generated=1)
    seq3.num_computed_tokens = 8

    # 创建调度输出
    plan = SchedulerOutput(
        scheduled_requests=[
            ScheduledRequest(request_id="req-1", num_new_tokens=1),
            ScheduledRequest(request_id="req-2", num_new_tokens=1),
            ScheduledRequest(request_id="req-3", num_new_tokens=1),
        ],
        num_decode_tokens=3,
    )

    running_sequences = {
        "req-1": seq1,
        "req-2": seq2,
        "req-3": seq3,
    }

    # 执行
    output = model_runner.execute(plan, running_sequences)

    # 验证
    assert len(output.sampled_token_ids) == 3
    assert all(req_id in output.sampled_token_ids for req_id in ["req-1", "req-2", "req-3"])
    assert all(req_id in output.logprobs for req_id in ["req-1", "req-2", "req-3"])


def test_execute_mixed_prefill_decode(model_runner):
    """测试混合 prefill + decode"""
    # Decode 序列
    seq1 = create_sequence("req-1", prompt_len=10, num_generated=1)
    seq1.num_computed_tokens = 10

    # Prefill 序列
    seq2 = create_sequence("req-2", prompt_len=20, num_generated=0)

    # 创建调度输出
    plan = SchedulerOutput(
        scheduled_requests=[
            ScheduledRequest(request_id="req-1", num_new_tokens=1),
            ScheduledRequest(request_id="req-2", num_new_tokens=20),
        ],
        num_prefill_tokens=20,
        num_decode_tokens=1,
    )

    running_sequences = {
        "req-1": seq1,
        "req-2": seq2,
    }

    # 执行
    output = model_runner.execute(plan, running_sequences)

    # 验证
    assert len(output.sampled_token_ids) == 2
    assert "req-1" in output.sampled_token_ids
    assert "req-2" in output.sampled_token_ids


def test_execute_with_kv_cache(model_runner):
    """测试 KV Cache 处理"""
    # 创建带 KV cache 的序列
    seq = create_sequence("req-1", prompt_len=10, num_generated=1)
    seq.num_computed_tokens = 10

    # 添加 dummy KV cache
    seq.past_key_values = [
        (torch.randn(1, 4, 10, 16), torch.randn(1, 4, 10, 16)),
        (torch.randn(1, 4, 10, 16), torch.randn(1, 4, 10, 16)),
    ]

    plan = SchedulerOutput(
        scheduled_requests=[ScheduledRequest(request_id="req-1", num_new_tokens=1)],
        num_decode_tokens=1,
    )

    running_sequences = {"req-1": seq}

    # 执行
    output = model_runner.execute(plan, running_sequences)

    # 验证
    assert len(output.sampled_token_ids) == 1
    assert "req-1" in output.sampled_token_ids

    # KV cache 应该被更新
    if "req-1" in output.new_past_key_values:
        new_kv = output.new_past_key_values["req-1"]
        assert new_kv is not None
        assert len(new_kv) == 2  # 2 layers


def test_execute_mixed_batch_keeps_decode_cache(model_runner):
    """混合 prefill/decode 批次中，decode 序列的 cache 必须传入模型

    回归测试：之前混合批次时 batch_past_key_values 被整体置 None，
    decode 序列会丢失全部历史。
    """
    # Decode 序列（prefill 已完成，携带 10 个 token 的 cache）
    decode_seq = create_sequence("req-decode", prompt_len=10, num_generated=1)
    decode_seq.num_computed_tokens = 10
    decode_seq.past_key_values = [
        (torch.randn(1, 4, 10, 16), torch.randn(1, 4, 10, 16)),
        (torch.randn(1, 4, 10, 16), torch.randn(1, 4, 10, 16)),
    ]

    # Prefill 序列（无 cache）
    prefill_seq = create_sequence("req-prefill", prompt_len=20, num_generated=0)

    plan = SchedulerOutput(
        scheduled_requests=[
            ScheduledRequest(request_id="req-decode", num_new_tokens=1),
            ScheduledRequest(request_id="req-prefill", num_new_tokens=20),
        ],
        num_prefill_tokens=20,
        num_decode_tokens=1,
    )

    running_sequences = {"req-decode": decode_seq, "req-prefill": prefill_seq}

    output = model_runner.execute(plan, running_sequences)

    assert len(output.sampled_token_ids) == 2

    # decode 序列的 cache 应在原有 10 个 token 上追加 1 个，而不是从零开始
    decode_cache = output.new_past_key_values["req-decode"]
    assert len(decode_cache) == 2  # 2 layers
    key_cache, _ = decode_cache[0]
    assert key_cache.shape[2] == 11, f"decode cache 长度应为 11，实际 {key_cache.shape[2]}"

    # prefill 序列应生成全新 cache（长度 = prompt 长度）
    prefill_cache = output.new_past_key_values["req-prefill"]
    assert prefill_cache is not None
    prefill_key, _ = prefill_cache[0]
    assert prefill_key.shape[2] == 20


# ============================================================================
# 采样测试
# ============================================================================


def test_sampling_deterministic(model_runner):
    """测试确定性采样（温度=0）"""
    # Note: 当前实现使用默认温度，此测试验证采样正常工作
    seq = create_sequence("req-1", prompt_len=10, num_generated=0)

    plan = SchedulerOutput(
        scheduled_requests=[ScheduledRequest(request_id="req-1", num_new_tokens=10)],
        num_prefill_tokens=10,
    )

    running_sequences = {"req-1": seq}

    # 执行多次，验证采样结果
    output1 = model_runner.execute(plan, running_sequences)

    # 验证基本输出
    assert "req-1" in output1.sampled_token_ids
    assert 0 <= output1.sampled_token_ids["req-1"] < 1000  # 在 vocab 范围内
    assert output1.logprobs["req-1"] <= 0.0  # log prob 应该 <= 0


def test_logprob_values(model_runner):
    """测试 logprob 值的有效性"""
    seq = create_sequence("req-1", prompt_len=5, num_generated=0)

    plan = SchedulerOutput(
        scheduled_requests=[ScheduledRequest(request_id="req-1", num_new_tokens=5)],
        num_prefill_tokens=5,
    )

    running_sequences = {"req-1": seq}

    output = model_runner.execute(plan, running_sequences)

    # Log 概率应该是负数
    assert output.logprobs["req-1"] <= 0.0
    # Log 概率应该在合理范围内（不会是 -inf 或 nan）
    assert not torch.isnan(torch.tensor(output.logprobs["req-1"]))
    assert not torch.isinf(torch.tensor(output.logprobs["req-1"]))


def test_greedy_sample_batch_matches_per_row():
    """批量 greedy 与逐行 greedy 必须选出完全相同的 token。"""
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(6, 1000, generator=generator)
    batch_tokens = Sampler.greedy_sample_batch(logits)
    row_tokens = torch.tensor([Sampler.greedy_sample(row) for row in logits])
    assert torch.equal(batch_tokens, row_tokens)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
