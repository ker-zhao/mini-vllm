"""张量并行的切分层。

切分约定（Megatron 风格）
------------------------
- **列并行**（:class:`ColumnParallelLinear`）：权重按**输出维**切。
  本 rank 只算输出的一部分，**不需要**集合通信。
- **行并行**（:class:`RowParallelLinear`）：权重按**输入维**切。
  每个 rank 算的是部分和，输出必须 all-reduce 才等价于完整权重的结果。
- **词表并行**（:class:`VocabParallelEmbedding`）：权重按**词表维**切。
  lookup 后需要 all-reduce（不同 token 由不同 rank 持有）。

权重加载
--------
参数按**局部形状**分配（即 ``全局形状 / tp_size``），因此加载 checkpoint 时
必须切片。切分逻辑归层自己所有——层实现 :meth:`tp_load_weight`，
:func:`collect_weight_loaders` 遍历模型收集 ``参数名 -> 层`` 的映射，
:func:`minivllm.models.qwen.loader.load_qwen_weights` 据此分发。

这样任何新模型只要用这些层，加载器无需知道任何切分细节。

张量并行关闭时（``tp_size == 1``），局部形状等于全局形状，切分退化为恒等，
``all_reduce`` 是 no-op，数值与单卡逐位一致。
"""

import math
from collections.abc import Mapping
from typing import Protocol, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from minivllm.distributed.comm import all_reduce
from minivllm.distributed.switch import tp_rank, tp_size

__all__ = [
    "ColumnParallelLinear",
    "ParallelLMHead",
    "QKVParallelLinear",
    "RowParallelLinear",
    "SupportsTpLoadWeight",
    "VocabParallelEmbedding",
    "collect_weight_loaders",
]


class SupportsTpLoadWeight(Protocol):
    """能自行把全局权重切片后写入本地参数的层"""

    def tp_load_weight(self, name: str, loaded_weight: torch.Tensor) -> None: ...


def _check_divisible(name: str, total: int, world: int) -> int:
    """校验维度可被 tp_size 整除，返回每个 rank 应持有的长度"""
    if world > 1 and total % world != 0:
        raise ValueError(
            f"{name}={total} 无法被 tp_size={world} 整除。"
            "第一版不支持词表/维度的 padding，请改用能整除的 tp_size"
        )
    return total // world


def _init_linear_params(weight: nn.Parameter, bias: nn.Parameter | None) -> None:
    """
    按 :class:`torch.nn.Linear` 的默认方案初始化。

    推理场景下参数总会被 checkpoint 覆盖，但初始化必须是**有限值**：
    直接用 ``torch.empty`` 会让未加载权重的模块（如只做数值对照的单元测试）
    拿到未初始化内存，表现为 NaN。缺失权重由加载器的参数校验负责发现。
    """
    nn.init.kaiming_uniform_(weight, a=math.sqrt(5))
    if bias is not None:
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(weight)
        bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(bias, -bound, bound)


class ColumnParallelLinear(nn.Module):
    """
    输出维切分的线性层。

    全局权重 ``[out_features, in_features]``，本 rank 持有
    ``[out_features // tp_size, in_features]`` 的行块。因为输出的每一行是
    独立计算的，各 rank 的结果拼起来就是完整输出，**无需通信**。
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        world = tp_size()
        self.in_features = in_features
        self.out_features = out_features  # 全局
        self.out_features_per_partition = _check_divisible("out_features", out_features, world)
        self.tp_world_size = world

        self.weight = nn.Parameter(torch.empty(self.out_features_per_partition, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(self.out_features_per_partition))
        else:
            self.register_parameter("bias", None)

        _init_linear_params(self.weight, self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)

    def tp_load_weight(self, name: str, loaded_weight: torch.Tensor) -> None:
        param = getattr(self, name)
        _copy_shard(param, loaded_weight, dim=0)


class ParallelLMHead(ColumnParallelLinear):
    """
    词表维切分的输出投影。

    输出 logits 是**分片**的（``[..., vocab / tp_size]``），需要由
    :meth:`minivllm.model_runner.ModelRunner._sample_batch` 负责 all-gather 回全量
    才能采样。
    """

    def __init__(self, in_features: int, vocab_size: int):
        super().__init__(in_features, vocab_size, bias=False)


class QKVParallelLinear(ColumnParallelLinear):
    """
    融合 QKV 的列并行层：输出按 Q / K / V **三段分别切分**。

    Qwen 的 ``c_attn`` 把 Q、K、V 拼在一个 ``[q+2*kv, hidden]`` 矩阵里
    （布局 ``[Q | K | V]``）。按 head 做张量并行时，rank r 需要的是**每段各自**
    的第 r 个 head 块——三段互不相邻的行块，因此不能沿用整块连续切片。

    只要各 rank 的 Q head 与 KV head 都按 rank 连续同序划分，
    PagedAttention 的 Triton kernel 就能直接从张量形状推出 head 数，
    无需任何额外映射。
    """

    def __init__(
        self,
        in_features: int,
        q_features: int,
        kv_features: int,
        bias: bool = True,
    ):
        world = tp_size()
        self.q_features = q_features
        self.kv_features = kv_features
        self.q_features_per_partition = _check_divisible("q_features", q_features, world)
        self.kv_features_per_partition = _check_divisible("kv_features", kv_features, world)

        super().__init__(in_features, q_features + 2 * kv_features, bias=bias)

    def tp_load_weight(self, name: str, loaded_weight: torch.Tensor) -> None:
        param = getattr(self, name)
        _copy_qkv_shard(param, loaded_weight, self.q_features, self.kv_features)


class RowParallelLinear(nn.Module):
    """
    输入维切分的线性层。

    全局权重 ``[out_features, in_features]``，本 rank 持有
    ``[out_features, in_features // tp_size]`` 的列块。每个 rank 算出的都是
    **部分和**，因此 forward 末尾必须 all-reduce。

    bias 沿输出维（不切分），所以只能在 all-reduce **之后**加——否则会被
    重复累加 tp_size 次。
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        world = tp_size()
        self.in_features = in_features
        self.out_features = out_features
        self.in_features_per_partition = _check_divisible("in_features", in_features, world)
        self.tp_world_size = world

        self.weight = nn.Parameter(torch.empty(out_features, self.in_features_per_partition))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)

        _init_linear_params(self.weight, self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 先算部分和（不加 bias），归约后再加，避免 bias 被累加多次
        output = F.linear(x, self.weight, None)
        output = all_reduce(output)
        if self.bias is not None:
            output = output + self.bias
        return output

    def tp_load_weight(self, name: str, loaded_weight: torch.Tensor) -> None:
        param = getattr(self, name)
        # bias 不切分，走默认路径直接拷贝
        dim = 1 if name == "weight" else None
        _copy_shard(param, loaded_weight, dim=dim)


class VocabParallelEmbedding(nn.Module):
    """
    按词表维切分的 embedding。

    每个 rank 只持有 ``[vocab_start, vocab_end)`` 这一段词表的向量。
    lookup 时必须先把**不属于本 rank 范围**的 token id mask 成 0，
    否则会越界；被 mask 掉的位置由真正持有它们的 rank 在 all-reduce 中贡献。
    """

    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        world = tp_size()
        self.num_embeddings = num_embeddings  # 全局
        self.embedding_dim = embedding_dim
        self.num_embeddings_per_partition = _check_divisible(
            "num_embeddings", num_embeddings, world
        )
        self.tp_world_size = world

        self.vocab_start_index = tp_rank() * self.num_embeddings_per_partition
        self.vocab_end_index = self.vocab_start_index + self.num_embeddings_per_partition

        self.weight = nn.Parameter(torch.empty(self.num_embeddings_per_partition, embedding_dim))
        # 与 nn.Embedding 的默认初始化一致，保证未加载权重时是有限值
        nn.init.normal_(self.weight)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.tp_world_size == 1:
            return F.embedding(input_ids, self.weight)

        # 把落在别的 rank 词表范围内的 id 暂时挪到 0，保证 lookup 不越界
        shifted = input_ids - self.vocab_start_index
        out_of_range = (shifted < 0) | (shifted >= self.num_embeddings_per_partition)
        masked_ids = shifted.masked_fill(out_of_range, 0)

        output = F.embedding(masked_ids, self.weight)
        # 不属于本 rank 的位置置 0，再由持有它们的 rank 在 all-reduce 中补齐
        output = output.masked_fill(out_of_range.unsqueeze(-1), 0.0)
        return all_reduce(output)

    def tp_load_weight(self, name: str, loaded_weight: torch.Tensor) -> None:
        param = getattr(self, name)
        _copy_shard(param, loaded_weight, dim=0)


def _copy_shard(param: nn.Parameter, loaded_weight: torch.Tensor, dim: int | None) -> None:
    """
    把全局权重按本 rank 切分后写入 param。

    ``dim`` 为 None 表示该参数不切分（如行并行层的 bias），要求形状完全一致。
    """
    world = tp_size()

    if dim is None or world == 1:
        if param.shape != loaded_weight.shape:
            raise ValueError(
                f"权重形状不匹配: 期望 {tuple(param.shape)}，实际 {tuple(loaded_weight.shape)}"
            )
        param.data.copy_(loaded_weight)
        return

    local_len = param.shape[dim]
    start = tp_rank() * local_len
    if start + local_len > loaded_weight.shape[dim]:
        raise ValueError(
            f"切分越界: dim={dim} 上本 rank 需要 [{start}, {start + local_len})，"
            f"但全局长度只有 {loaded_weight.shape[dim]}"
        )
    param.data.copy_(loaded_weight.narrow(dim, start, local_len))


def _copy_qkv_shard(
    param: nn.Parameter,
    loaded_weight: torch.Tensor,
    q_features: int,
    kv_features: int,
) -> None:
    """
    把融合的 QKV 权重按三段分别切分后写入 param。

    全局布局 ``[Q(q_features) | K(kv_features) | V(kv_features)]``，
    rank r 从每段中各取第 r 个连续块。
    """
    world = tp_size()

    if world == 1:
        if param.shape != loaded_weight.shape:
            raise ValueError(
                f"QKV 权重形状不匹配: 期望 {tuple(param.shape)}，实际 {tuple(loaded_weight.shape)}"
            )
        param.data.copy_(loaded_weight)
        return

    segment_starts = (0, q_features, q_features + kv_features)
    segment_sizes = (q_features, kv_features, kv_features)
    local_sizes = (
        q_features // world,
        kv_features // world,
        kv_features // world,
    )

    expected_rows = sum(local_sizes)
    if param.shape[0] != expected_rows:
        raise ValueError(f"QKV 参数行数不匹配: 期望 {expected_rows}，实际 {param.shape[0]}")

    rank = tp_rank()
    pieces = []
    for start, size, local in zip(segment_starts, segment_sizes, local_sizes, strict=True):
        offset = start + rank * local
        if offset + local > start + size:
            raise ValueError(
                f"QKV 切分越界: 段 [{start}, {start + size}) 上请求 [{offset}, {offset + local})"
            )
        pieces.append(loaded_weight.narrow(0, offset, local))

    param.data.copy_(torch.cat(pieces, dim=0))


def collect_weight_loaders(
    model: nn.Module,
) -> Mapping[str, tuple[SupportsTpLoadWeight, str]]:
    """
    遍历模型，收集 ``完整参数名 -> (所属层, 层内参数名)`` 的映射。

    只有实现了 ``tp_load_weight`` 的层会被收集；未出现在映射中的参数走原来的
    "形状一致就拷贝"路径，因此对未接入张量并行的模型零影响。
    """
    mapping: dict[str, tuple[SupportsTpLoadWeight, str]] = {}
    for module_name, module in model.named_modules():
        if not hasattr(module, "tp_load_weight"):
            continue
        sharded_layer = cast(SupportsTpLoadWeight, module)
        for param_name, _ in module.named_parameters(recurse=False):
            full_name = f"{module_name}.{param_name}" if module_name else param_name
            mapping[full_name] = (sharded_layer, param_name)
    return mapping
