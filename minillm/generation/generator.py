"""Text generator with autoregressive generation loop."""

import torch

from ..models.base_model import BaseModel
from .request import GenerationRequest
from .sampler import Sampler
from .sequence import Sequence


class Generator:
    """
    文本生成器

    负责自回归生成的主循环
    """

    def __init__(self, model: BaseModel, device: str = "cpu"):
        self.model = model
        self.device = device
        self.sampler = Sampler()

    def generate(self, request: GenerationRequest, verbose: bool = False) -> Sequence:
        """
        执行文本生成

        Args:
            request: 生成请求
            verbose: 是否打印详细信息

        Returns:
            完成的 Sequence
        """
        # 1. 初始化 Sequence
        if request.prompt_token_ids is None:
            raise ValueError("prompt_token_ids must be provided")

        # 确保 prompt_token_ids 在正确的设备上
        prompt_token_ids = request.prompt_token_ids.to(self.device)

        sequence = Sequence(request_id=request.request_id, prompt_token_ids=prompt_token_ids)

        # 2. 自回归生成循环
        while not sequence.finished:
            # 检查是否达到最大长度
            if sequence.num_generated_tokens >= request.max_tokens:
                sequence.mark_finished("max_tokens")
                break

            # 3. 获取当前完整序列
            input_ids = sequence.all_token_ids.unsqueeze(0)
            # input_ids 已经在正确的设备上（因为 sequence 内部已确保）

            # 4. Forward pass
            with torch.no_grad():
                logits = self.model(input_ids)  # [1, seq_len, vocab_size]

            # 5. 获取最后一个 token 的 logits
            next_token_logits = logits[0, -1, :]  # [vocab_size]

            # 6. 采样下一个 token
            next_token_id = self.sampler.sample(
                next_token_logits,
                temperature=request.temperature,
                top_k=request.top_k,
                top_p=request.top_p,
            )

            # 7. 计算 log 概率
            probs = torch.softmax(next_token_logits, dim=-1)
            logprob = torch.log(probs[next_token_id]).item()

            # 8. 添加到序列
            sequence.add_token(next_token_id, logprob)

            if verbose:
                print(f"Generated token {sequence.num_generated_tokens}: {next_token_id}")

            # 9. 检查停止条件
            if request.stop_tokens and next_token_id in request.stop_tokens:
                sequence.mark_finished("stop_token")
                break

        return sequence

    def generate_batch(
        self, requests: list[GenerationRequest], verbose: bool = False
    ) -> list[Sequence]:
        """
        批量生成（未来实现）

        当前版本：串行处理每个请求
        未来优化：真正的批量并行处理
        """
        sequences = []
        for request in requests:
            sequence = self.generate(request, verbose=verbose)
            sequences.append(sequence)

        return sequences
