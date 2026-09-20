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

    def __init__(self, model: BaseModel, device: str = "cpu", eos_token_id: int = 0):
        self.model = model
        self.device = device
        self.sampler = Sampler()
        self.eos_token_id = eos_token_id

    def generate(
        self, request: GenerationRequest, use_cache: bool = True, verbose: bool = False
    ) -> Sequence:
        """
        执行文本生成

        Args:
            request: 生成请求
            use_cache: 是否使用 KV Cache（默认开启）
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

        # 2. Prefill 阶段：处理整个 prompt
        input_ids = sequence.prompt_token_ids.unsqueeze(0)  # [1, prompt_len]

        with torch.no_grad():
            logits, past_key_values = self.model(input_ids, use_cache=use_cache)

        if use_cache:
            sequence.past_key_values = past_key_values

        # 3. 获取最后一个 token 的 logits
        next_token_logits = logits[0, -1, :]  # [vocab_size]

        # 4. 采样第一个 token
        next_token_id = self.sampler.sample(
            next_token_logits,
            temperature=request.temperature,
            top_k=request.top_k,
            top_p=request.top_p,
        )

        # 5. 计算 log 概率
        probs = torch.softmax(next_token_logits, dim=-1)
        logprob = torch.log(probs[next_token_id]).item()

        # 6. 添加到序列
        sequence.add_token(next_token_id, logprob)

        if verbose:
            print(f"Generated token {sequence.num_generated_tokens}: {next_token_id}")

        # 7. 检查停止条件
        if next_token_id == self.eos_token_id or self._check_stop_sequence(request, sequence):
            sequence.mark_finished("stop_token")
            return sequence

        # 8. Decode 阶段：自回归生成循环
        while not sequence.finished:
            # 检查是否达到最大长度
            if sequence.num_generated_tokens >= request.max_tokens:
                sequence.mark_finished("max_tokens")
                break

            # 9. 只用最后生成的 token 作为输入
            input_ids = torch.tensor([[next_token_id]], device=self.device)

            # 10. Forward pass with cache
            with torch.no_grad():
                if use_cache:
                    logits, past_key_values = self.model(
                        input_ids, past_key_values=sequence.past_key_values, use_cache=True
                    )
                    sequence.past_key_values = past_key_values
                else:
                    # 不使用 cache，需要传入完整序列
                    input_ids = sequence.all_token_ids.unsqueeze(0)
                    logits, _ = self.model(input_ids, use_cache=False)

            # 11. 获取最后一个 token 的 logits
            next_token_logits = logits[0, -1, :]  # [vocab_size]

            # 12. 采样下一个 token
            next_token_id = self.sampler.sample(
                next_token_logits,
                temperature=request.temperature,
                top_k=request.top_k,
                top_p=request.top_p,
            )

            # 13. 计算 log 概率
            probs = torch.softmax(next_token_logits, dim=-1)
            logprob = torch.log(probs[next_token_id]).item()

            # 14. 添加到序列
            sequence.add_token(next_token_id, logprob)

            if verbose:
                print(f"Generated token {sequence.num_generated_tokens}: {next_token_id}")

            # 15. 检查停止条件
            if self._check_stop_sequence(request, sequence):
                sequence.mark_finished("stop_token")
                break

        return sequence

    @staticmethod
    def _check_stop_sequence(request: GenerationRequest, sequence: Sequence) -> bool:
        """检查尾部是否命中停止序列；命中则记录并返回 True"""
        stop_len = request.matched_stop_length(sequence.generated_token_ids)
        if not stop_len:
            return False
        sequence.mark_stop_sequence(stop_len)
        return True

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
