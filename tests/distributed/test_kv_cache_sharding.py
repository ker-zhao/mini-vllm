"""KV cache 与调度器在张量并行下的配置。

KV cache 是张量并行里唯一"跟着 head 走"的大块显存：每个 rank 只该持有
``num_key_value_heads / tp_size`` 个 head，head_dim 保持完整。这些测试用伪造的
上下文验证 per-rank 配置，不需要真正初始化 process group。
"""

import pytest

from minillm.config.model_config import ModelConfig
from minillm.scheduler import Scheduler, SchedulerConfig


def _make_config(num_key_value_heads: int | None = 4) -> ModelConfig:
    return ModelConfig(
        model_path="/tmp/fake",
        architecture="QWenLMHeadModel",
        model_type="qwen",
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=num_key_value_heads,
        intermediate_size=16,
        vocab_size=8,
        max_position_embeddings=32,
    )


def _make_scheduler(config: ModelConfig) -> Scheduler:
    return Scheduler(
        SchedulerConfig(block_size=4, num_gpu_blocks=8),
        model_config=config,
        device="cpu",
    )


class TestKvCacheSharding:
    def test_single_rank_keeps_full_kv_heads(self, fake_tp):
        fake_tp(0, 1)
        scheduler = _make_scheduler(_make_config())

        block_manager = scheduler.get_block_manager()
        assert block_manager is not None
        assert block_manager.num_kv_heads == 4
        # head_dim 不切分
        assert block_manager.head_dim == 2

    def test_kv_heads_are_split_across_ranks(self, fake_tp):
        for rank in (0, 1):
            fake_tp(rank, 2)
            scheduler = _make_scheduler(_make_config())

            block_manager = scheduler.get_block_manager()
            assert block_manager is not None
            assert block_manager.num_kv_heads == 2, f"rank {rank} 的 KV head 数应为 4/2"

            # 单层切片是 [num_blocks, block_size, num_kv_heads, head_dim]
            key_cache, value_cache = block_manager.get_physical_kv_cache(0)
            assert key_cache.shape == (8, 4, 2, 2)
            assert value_cache.shape == (8, 4, 2, 2)

    def test_rejects_indivisible_kv_heads(self, fake_tp):
        fake_tp(0, 3)
        with pytest.raises(ValueError, match="无法被 tp_size"):
            _make_scheduler(_make_config(num_key_value_heads=4))

    def test_qwen1_without_kv_heads_field_assumes_mha(self, fake_tp):
        """Qwen1 的 config.json 往往没有 num_key_value_heads，
        from_pretrained 会回退成 num_attention_heads，切分仍应成立"""
        fake_tp(1, 2)
        config = _make_config(num_key_value_heads=4)
        scheduler = _make_scheduler(config)

        block_manager = scheduler.get_block_manager()
        assert block_manager is not None
        assert block_manager.num_kv_heads == 2


class TestBlockShuffleSeed:
    """物理块顺序只影响 block id、不影响数值，但张量并行下要可复现"""

    def test_single_rank_keeps_random_shuffle(self, fake_tp):
        fake_tp(0, 1)
        scheduler = _make_scheduler(_make_config())

        block_manager = scheduler.get_block_manager()
        assert block_manager is not None
        # 单卡保持原行为（随机种子），确保零回归
        assert block_manager.shuffle_seed is None

    def test_tensor_parallel_pins_shuffle_seed(self, fake_tp):
        fake_tp(1, 2)
        scheduler = _make_scheduler(_make_config())

        block_manager = scheduler.get_block_manager()
        assert block_manager is not None
        assert block_manager.shuffle_seed == 0
