"""Sampling strategies for token generation."""

import torch
import torch.nn.functional


class Sampler:
    """Token 采样器"""

    @staticmethod
    def greedy_sample(logits: torch.Tensor) -> int:
        """
        贪婪采样 - 选择概率最高的 token

        Args:
            logits: [vocab_size] 的 logits

        Returns:
            token_id
        """
        return int(logits.float().argmax().item())

    @staticmethod
    def greedy_sample_batch(logits: torch.Tensor) -> torch.Tensor:
        """批量贪心采样，返回 ``[batch]`` 的 token id（不触发同步）。"""
        return logits.argmax(dim=-1)

    @staticmethod
    def temperature_sample(logits: torch.Tensor, temperature: float = 1.0) -> int:
        """
        温度采样

        Args:
            logits: [vocab_size] 的 logits
            temperature: 温度参数，越小越确定

        Returns:
            token_id
        """
        if temperature == 0.0:
            return Sampler.greedy_sample(logits)

        # 应用温度（升到 fp32 再做 softmax，避免 fp16 下精度不足）
        logits = logits.float() / temperature
        probs = torch.nn.functional.softmax(logits, dim=-1)

        # 采样
        return int(torch.multinomial(probs, num_samples=1).item())

    @staticmethod
    def top_k_sample(logits: torch.Tensor, k: int, temperature: float = 1.0) -> int:
        """
        Top-K 采样 - 只从概率最高的 K 个 token 中采样

        Args:
            logits: [vocab_size] 的 logits
            k: 保留的 top-k 个 tokens
            temperature: 温度参数

        Returns:
            token_id
        """
        # 获取 top-k（升到 fp32，后续 softmax 需要足够精度）
        logits = logits.float()
        top_k_logits, top_k_indices = torch.topk(logits, k)

        # temperature=0 时使用贪婪采样
        if temperature == 0.0:
            return int(top_k_indices[0].item())

        # 应用温度并 softmax
        top_k_logits = top_k_logits / temperature
        probs = torch.nn.functional.softmax(top_k_logits, dim=-1)

        # 采样
        sampled_idx = int(torch.multinomial(probs, num_samples=1).item())
        return int(top_k_indices[sampled_idx].item())

    @staticmethod
    def top_p_sample(logits: torch.Tensor, p: float, temperature: float = 1.0) -> int:
        """
        Top-P (Nucleus) 采样 - 从累积概率达到 p 的最小集合中采样

        Args:
            logits: [vocab_size] 的 logits
            p: 累积概率阈值
            temperature: 温度参数

        Returns:
            token_id
        """
        # temperature=0 时使用贪婪采样
        if temperature == 0.0:
            return Sampler.greedy_sample(logits)

        # 应用温度（升到 fp32：排序 + cumsum 在 fp16 下误差会累积）
        logits = logits.float() / temperature
        probs = torch.nn.functional.softmax(logits, dim=-1)

        # 排序
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)

        # 计算累积概率
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        # 找到累积概率超过 p 的位置
        sorted_indices_to_remove = cumulative_probs > p

        # 保留至少一个 token
        sorted_indices_to_remove[0] = False

        # 过滤
        filtered_probs = sorted_probs.clone()
        filtered_probs[sorted_indices_to_remove] = 0.0

        # 重新归一化
        filtered_probs = filtered_probs / filtered_probs.sum()

        # 采样
        sampled_idx = int(torch.multinomial(filtered_probs, num_samples=1).item())
        return int(sorted_indices[sampled_idx].item())

    @staticmethod
    def sample(
        logits: torch.Tensor,
        temperature: float = 1.0,
        top_k: int = -1,
        top_p: float = 1.0,
    ) -> int:
        """
        统一采样接口 - 根据参数选择采样策略

        Args:
            logits: [vocab_size] 的 logits
            temperature: 温度参数
            top_k: top-k 参数，-1 表示不使用
            top_p: top-p 参数，1.0 表示不使用

        Returns:
            token_id
        """
        if temperature == 0.0:
            return Sampler.greedy_sample(logits)

        if top_k > 0:
            return Sampler.top_k_sample(logits, top_k, temperature)

        if top_p < 1.0:
            return Sampler.top_p_sample(logits, top_p, temperature)

        return Sampler.temperature_sample(logits, temperature)
