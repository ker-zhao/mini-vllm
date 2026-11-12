"""切分层的单元测试。

验证各 rank 拿到的权重切片正确，并且**把所有 rank 的分片拼回去等于原始权重**
（这是张量并行正确性的根本保证）。全部为纯 CPU 测试，不需要多进程。
"""

import pytest
import torch

from minivllm.distributed.tp_layers import (
    ColumnParallelLinear,
    ParallelLMHead,
    QKVParallelLinear,
    RowParallelLinear,
    VocabParallelEmbedding,
    collect_weight_loaders,
)


def _gather_shards(shards: list[torch.Tensor], dim: int) -> torch.Tensor:
    return torch.cat(shards, dim=dim)


class TestColumnParallelLinear:
    def test_shapes_without_tp(self, fake_tp):
        fake_tp(0, 1)
        layer = ColumnParallelLinear(4, 8, bias=True)

        assert layer.weight.shape == (8, 4)
        assert layer.bias is not None and layer.bias.shape == (8,)

    def test_output_dim_is_split_across_ranks(self, fake_tp):
        global_weight = torch.arange(32, dtype=torch.float32).reshape(8, 4)

        shards = []
        for rank in range(2):
            fake_tp(rank, 2)
            layer = ColumnParallelLinear(4, 8, bias=False)
            assert layer.weight.shape == (4, 4)
            layer.tp_load_weight("weight", global_weight)
            shards.append(layer.weight.data.clone())

        # rank0 拿前 4 行，rank1 拿后 4 行
        assert torch.equal(shards[0], global_weight[0:4])
        assert torch.equal(shards[1], global_weight[4:8])
        assert torch.equal(_gather_shards(shards, dim=0), global_weight)

    def test_bias_is_split_like_weight(self, fake_tp):
        global_bias = torch.arange(8, dtype=torch.float32)

        for rank in range(2):
            fake_tp(rank, 2)
            layer = ColumnParallelLinear(4, 8, bias=True)
            layer.tp_load_weight("bias", global_bias)

            expected = global_bias[rank * 4 : (rank + 1) * 4]
            assert torch.equal(layer.bias.data, expected)

    def test_rejects_indivisible_out_features(self, fake_tp):
        fake_tp(0, 3)
        with pytest.raises(ValueError, match="无法被 tp_size"):
            ColumnParallelLinear(4, 8, bias=False)


class TestParallelLMHead:
    def test_vocab_is_split_along_dim0(self, fake_tp):
        vocab_size, hidden = 12, 3
        global_weight = torch.arange(vocab_size * hidden, dtype=torch.float32).reshape(
            vocab_size, hidden
        )

        shards = []
        for rank in range(3):
            fake_tp(rank, 3)
            head = ParallelLMHead(hidden, vocab_size)
            assert head.weight.shape == (4, hidden)
            head.tp_load_weight("weight", global_weight)
            shards.append(head.weight.data.clone())

        assert torch.equal(_gather_shards(shards, dim=0), global_weight)


class TestRowParallelLinear:
    def test_input_dim_is_split_across_ranks(self, fake_tp):
        global_weight = torch.arange(24, dtype=torch.float32).reshape(4, 6)

        shards = []
        for rank in range(3):
            fake_tp(rank, 3)
            layer = RowParallelLinear(6, 4, bias=False)
            assert layer.weight.shape == (4, 2)
            layer.tp_load_weight("weight", global_weight)
            shards.append(layer.weight.data.clone())

        # 每列块按 rank 连续划分
        assert torch.equal(shards[0], global_weight[:, 0:2])
        assert torch.equal(shards[1], global_weight[:, 2:4])
        assert torch.equal(shards[2], global_weight[:, 4:6])
        assert torch.equal(_gather_shards(shards, dim=1), global_weight)

    def test_bias_is_replicated_not_split(self, fake_tp):
        global_bias = torch.arange(4, dtype=torch.float32)

        for rank in range(2):
            fake_tp(rank, 2)
            layer = RowParallelLinear(6, 4, bias=True)
            layer.tp_load_weight("bias", global_bias)
            # 输出维不切分，每个 rank 都持完整的 bias
            assert torch.equal(layer.bias.data, global_bias)


class TestQKVParallelLinear:
    """c_attn 是融合的 [Q|K|V]，切分必须三段分别做，不能整体连续切"""

    def test_three_segments_are_split_independently(self, fake_tp):
        hidden = 8  # num_heads=4, head_dim=2
        global_weight = torch.arange(24 * hidden, dtype=torch.float32).reshape(24, hidden)

        shards = []
        for rank in range(2):
            fake_tp(rank, 2)
            layer = QKVParallelLinear(hidden, q_features=hidden, kv_features=hidden, bias=True)
            assert layer.weight.shape == (12, hidden)

            layer.tp_load_weight("weight", global_weight)
            shards.append(layer.weight.data.clone())

        # rank r 从 Q/K/V 三段各取第 r 个连续块（每段 4 行）
        expected_rank0 = torch.cat(
            [global_weight[0:4], global_weight[8:12], global_weight[16:20]], dim=0
        )
        expected_rank1 = torch.cat(
            [global_weight[4:8], global_weight[12:16], global_weight[20:24]], dim=0
        )

        assert torch.equal(shards[0], expected_rank0)
        assert torch.equal(shards[1], expected_rank1)

        # 拼回去要等于原始权重（顺序为 Q0 K0 V0 Q1 K1 V1，不是原顺序，
        # 但每个 head 对应的行必须完整且不重不漏）
        combined = _gather_shards(shards, dim=0)
        assert torch.equal(
            torch.sort(combined, dim=0).values, torch.sort(global_weight, dim=0).values
        )

    def test_bias_uses_same_segment_split(self, fake_tp):
        hidden = 8
        global_bias = torch.arange(24, dtype=torch.float32)

        for rank in range(2):
            fake_tp(rank, 2)
            layer = QKVParallelLinear(hidden, q_features=hidden, kv_features=hidden, bias=True)
            layer.tp_load_weight("bias", global_bias)

            expected = torch.cat(
                [
                    global_bias[rank * 4 : rank * 4 + 4],
                    global_bias[8 + rank * 4 : 8 + rank * 4 + 4],
                    global_bias[16 + rank * 4 : 16 + rank * 4 + 4],
                ]
            )
            assert torch.equal(layer.bias.data, expected)

    def test_gqa_layout_with_smaller_kv(self, fake_tp):
        """GQA：Q 比 KV 大时两段长度不同，切分仍需正确"""
        q_features, kv_features = 8, 4
        total = q_features + 2 * kv_features
        global_weight = torch.arange(total * 3, dtype=torch.float32).reshape(total, 3)

        for rank in range(2):
            fake_tp(rank, 2)
            layer = QKVParallelLinear(3, q_features=q_features, kv_features=kv_features, bias=True)
            assert layer.weight.shape == (q_features // 2 + 2 * (kv_features // 2), 3)

            layer.tp_load_weight("weight", global_weight)

            q_shard = global_weight[rank * 4 : rank * 4 + 4]
            k_shard = global_weight[8 + rank * 2 : 8 + rank * 2 + 2]
            v_shard = global_weight[12 + rank * 2 : 12 + rank * 2 + 2]
            assert torch.equal(layer.weight.data, torch.cat([q_shard, k_shard, v_shard], dim=0))


class TestVocabParallelEmbedding:
    def test_vocab_is_split_along_dim0(self, fake_tp):
        vocab_size, dim = 12, 4
        global_weight = torch.arange(vocab_size * dim, dtype=torch.float32).reshape(vocab_size, dim)

        shards = []
        for rank in range(3):
            fake_tp(rank, 3)
            emb = VocabParallelEmbedding(vocab_size, dim)
            assert emb.weight.shape == (4, dim)
            assert emb.vocab_start_index == rank * 4
            emb.tp_load_weight("weight", global_weight)
            shards.append(emb.weight.data.clone())

        assert torch.equal(_gather_shards(shards, dim=0), global_weight)

    def test_forward_matches_full_embedding_on_cpu_without_tp(self, fake_tp):
        """tp=1 时必须与 nn.Embedding 完全一致（零回归）"""
        fake_tp(0, 1)
        vocab_size, dim = 10, 4
        global_weight = torch.arange(vocab_size * dim, dtype=torch.float32).reshape(vocab_size, dim)

        emb = VocabParallelEmbedding(vocab_size, dim)
        emb.tp_load_weight("weight", global_weight)

        reference = torch.nn.Embedding(vocab_size, dim)
        reference.weight.data.copy_(global_weight)

        input_ids = torch.tensor([0, 3, 9, 1])
        assert torch.equal(emb(input_ids), reference(input_ids))


class _ToyAttention(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.c_attn = QKVParallelLinear(4, q_features=4, kv_features=4, bias=True)


class _ToyLayer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = _ToyAttention()


class _ToyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = VocabParallelEmbedding(8, 4)
        self.layers = torch.nn.ModuleList([_ToyLayer()])
        self.plain = torch.nn.Linear(4, 4)


class TestCollectWeightLoaders:
    def test_collects_parallel_layers_by_full_name(self, fake_tp):
        fake_tp(0, 2)

        mapping = collect_weight_loaders(_ToyModel())

        assert "embed.weight" in mapping
        assert "layers.0.attn.c_attn.weight" in mapping
        assert "layers.0.attn.c_attn.bias" in mapping
        # 未接入张量并行的层不应被收集（走原来的形状校验 + 拷贝路径）
        assert "plain.weight" not in mapping
