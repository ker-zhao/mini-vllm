"""Scheduler configuration."""

from dataclasses import dataclass

from .policy import SchedulingPolicy


@dataclass
class SchedulerConfig:
    """
    调度器配置

    Attributes:
        max_num_seqs: 最大并发序列数
        max_num_batched_tokens: 单批次最大 token 数（prefill + decode）
        max_model_len: 模型支持的最大序列长度
        policy: 调度策略（fcfs 或 priority）
        eos_token_id: 模型的 EOS token ID（用于判断生成结束）
        enable_paged_attention: 是否启用 Paged Attention
        block_size: 每个 block 的 token 数（用于 Paged Attention）
        num_gpu_blocks: GPU 上的 block 总数（用于 Paged Attention）
    """

    max_num_seqs: int = 256
    max_num_batched_tokens: int = 2048
    max_model_len: int = 2048
    policy: SchedulingPolicy = SchedulingPolicy.FCFS
    eos_token_id: int | None = None
    enable_paged_attention: bool = False  # 暂时禁用，待调试完成后启用
    block_size: int = 16
    num_gpu_blocks: int = 1024

    def __post_init__(self):
        """验证配置参数"""
        if self.max_num_seqs <= 0:
            raise ValueError(f"max_num_seqs must be positive, got {self.max_num_seqs}")

        if self.max_num_batched_tokens <= 0:
            raise ValueError(
                f"max_num_batched_tokens must be positive, got {self.max_num_batched_tokens}"
            )

        if self.max_model_len <= 0:
            raise ValueError(f"max_model_len must be positive, got {self.max_model_len}")

        if isinstance(self.policy, str):
            self.policy = SchedulingPolicy(self.policy)
