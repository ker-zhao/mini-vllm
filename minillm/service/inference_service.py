"""Inference service wrapper for the Engine."""

import codecs
import logging
import time
from collections.abc import Iterator

import torch

from minillm import Engine, SchedulerConfig
from minillm.generation.request import GenerationRequest
from minillm.models.base_model import BaseModel
from minillm.scheduler import SchedulingPolicy
from minillm.tokenizer import TokenizerWrapper

logger = logging.getLogger(__name__)


class InferenceService:
    """
    推理服务封装

    对 Engine 进行高级封装，提供请求验证、错误处理、并发控制等功能
    """

    def __init__(
        self,
        model: BaseModel,
        tokenizer: TokenizerWrapper,
        device: str = "cuda",
        max_concurrent: int = 8,
        max_model_len: int = 2048,
        max_num_batched_tokens: int = 2048,
        scheduling_policy: str = "fcfs",
    ):
        """
        初始化推理服务

        Args:
            model: 语言模型
            tokenizer: Tokenizer
            device: 设备
            max_concurrent: 最大并发请求数
            max_model_len: 最大模型长度
            max_num_batched_tokens: 最大批次 token 数
            scheduling_policy: 调度策略 (fcfs/priority)
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

        # 创建调度器配置
        policy = (
            SchedulingPolicy.FCFS
            if scheduling_policy.lower() == "fcfs"
            else SchedulingPolicy.PRIORITY
        )

        scheduler_config = SchedulerConfig(
            max_num_seqs=max_concurrent,
            max_model_len=max_model_len,
            max_num_batched_tokens=max_num_batched_tokens,
            policy=policy,
            eos_token_id=tokenizer.eos_token_id,
        )

        # 创建引擎
        # 传递 model.config 给 Engine，以便 Scheduler 可以初始化 BlockManager
        self.engine = Engine(
            model, scheduler_config=scheduler_config, device=device, model_config=model.config
        )

        # 统计信息
        self._total_requests = 0
        self._total_tokens_generated = 0
        self._total_time = 0.0

        logger.info(f"InferenceService initialized with max_concurrent={max_concurrent}")

    def generate(
        self,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = -1,
        stop_tokens: list[int] | None = None,
        request_id: str | None = None,
    ) -> dict:
        """
        同步生成单个请求

        Args:
            prompt: 输入文本
            max_tokens: 最大生成 token 数
            temperature: 温度参数
            top_p: Top-p 采样
            top_k: Top-k 采样
            stop_tokens: 停止 token 列表
            request_id: 请求 ID

        Returns:
            生成结果字典
        """
        try:
            # 验证参数
            self._validate_params(max_tokens, temperature, top_p, top_k)

            # Tokenize
            start_time = time.time()
            prompt_ids = torch.tensor(self.tokenizer.encode(prompt))

            # 创建请求
            if request_id is None:
                request_id = f"req-{int(time.time() * 1000)}"

            request = GenerationRequest(
                prompt=prompt,
                prompt_token_ids=prompt_ids,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                stop_tokens=stop_tokens,
                request_id=request_id,
            )

            # 生成
            sequence = self.engine.generate(request)

            # Decode
            generated_text = self.tokenizer.decode(sequence.generated_token_ids)
            elapsed = time.time() - start_time

            # 更新统计
            self._total_requests += 1
            self._total_tokens_generated += sequence.num_generated_tokens
            self._total_time += elapsed

            # 构建响应
            result = {
                "request_id": request_id,
                "prompt": prompt,
                "generated_text": generated_text,
                "num_prompt_tokens": len(prompt_ids),
                "num_generated_tokens": sequence.num_generated_tokens,
                "finish_reason": sequence.finish_reason,
                "elapsed_time": elapsed,
                "tokens_per_second": sequence.num_generated_tokens / elapsed if elapsed > 0 else 0,
            }

            logger.info(
                f"Request {request_id} completed: {sequence.num_generated_tokens} tokens "
                f"in {elapsed:.2f}s ({result['tokens_per_second']:.1f} tok/s)"
            )

            return result

        except Exception as e:
            logger.error(f"Generation failed: {e}")
            raise

    def generate_stream(
        self,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = -1,
        stop_tokens: list[int] | None = None,
        request_id: str | None = None,
    ) -> Iterator[dict]:
        """
        流式生成

        Args:
            prompt: 输入文本
            max_tokens: 最大生成 token 数
            temperature: 温度参数
            top_p: Top-p 采样
            top_k: Top-k 采样
            stop_tokens: 停止 token 列表
            request_id: 请求 ID

        Yields:
            生成的 token 字典
        """
        try:
            # 验证参数
            self._validate_params(max_tokens, temperature, top_p, top_k)

            # Tokenize
            start_time = time.time()
            prompt_ids = torch.tensor(self.tokenizer.encode(prompt))

            # 创建请求
            if request_id is None:
                request_id = f"req-{int(time.time() * 1000)}"

            request = GenerationRequest(
                prompt=prompt,
                prompt_token_ids=prompt_ids,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                stop_tokens=stop_tokens,
                request_id=request_id,
            )

            # 流式生成
            token_count = 0
            generated_token_ids = []  # 累积所有生成的 token（用于回退方案）
            previous_text = ""  # 记录上一次成功解码的完整文本（用于回退方案）

            # 检查 tokenizer 是否支持 convert_ids_to_tokens (byte-level)
            has_byte_tokens = hasattr(self.tokenizer.tokenizer, "convert_ids_to_tokens")

            # 为 byte-level tokenizer 初始化增量解码器（O(n) 优化）
            decoder = None
            if has_byte_tokens:
                decoder = codecs.getincrementaldecoder("utf-8")(errors="ignore")

            for token_id, logprob in self.engine.generate_stream(request):
                token_count += 1
                generated_token_ids.append(token_id)

                token_text = ""

                if has_byte_tokens and decoder is not None:
                    # 对于 byte-level tokenizer (如 Qwen)，使用增量解码器
                    # 优化：O(n) 复杂度，每次只处理新增的 token
                    try:
                        # 1. 获取当前 token 的字节表示
                        new_token_bytes = self.tokenizer.tokenizer.convert_ids_to_tokens([token_id])

                        # 2. 增量解码（decoder 内部维护未完成字节的缓冲区）
                        if new_token_bytes and isinstance(new_token_bytes[0], bytes):
                            # final=False: 允许保留不完整的 UTF-8 序列供下次使用
                            token_text = decoder.decode(new_token_bytes[0], final=False)
                        # 如果不是 bytes，说明是特殊 token，token_text 保持为空

                    except Exception:
                        # 如果出错，回退到标准解码方式
                        current_text = self.tokenizer.decode(generated_token_ids)
                        token_text = current_text[len(previous_text) :]
                        previous_text = current_text
                else:
                    # 普通 tokenizer，使用累积解码方式
                    current_text = self.tokenizer.decode(generated_token_ids)
                    token_text = current_text[len(previous_text) :]
                    previous_text = current_text

                # 优化：只 yield 非空的 token_text，减少网络流量
                if token_text:
                    yield {
                        "request_id": request_id,
                        "token_id": token_id,
                        "token_text": token_text,
                        "logprob": logprob,
                        "index": token_count - 1,
                        "finish_reason": None,
                    }

            # 处理 decoder 中可能残留的字节（最后的不完整序列）
            if has_byte_tokens and decoder is not None:
                try:
                    final_text = decoder.decode(b"", final=True)
                    if final_text:
                        yield {
                            "request_id": request_id,
                            "token_id": None,
                            "token_text": final_text,
                            "logprob": None,
                            "index": token_count,
                            "finish_reason": None,
                        }
                except Exception:
                    pass  # 忽略 final 解码错误

            # 最后一个 chunk，包含完成信息
            elapsed = time.time() - start_time
            self._total_requests += 1
            self._total_tokens_generated += token_count
            self._total_time += elapsed

            yield {
                "request_id": request_id,
                "token_id": None,
                "token_text": "",
                "logprob": None,
                "index": token_count,
                "finish_reason": "length",  # 简化处理
                "stats": {
                    "num_prompt_tokens": len(prompt_ids),
                    "num_generated_tokens": token_count,
                    "elapsed_time": elapsed,
                    "tokens_per_second": token_count / elapsed if elapsed > 0 else 0,
                },
            }

            logger.info(
                f"Stream request {request_id} completed: {token_count} tokens in {elapsed:.2f}s"
            )

        except Exception as e:
            logger.error(f"Stream generation failed: {e}")
            raise

    def generate_batch(
        self,
        prompts: list[str],
        max_tokens: int = 128,
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = -1,
    ) -> list[dict]:
        """
        批量生成

        Args:
            prompts: 输入文本列表
            max_tokens: 最大生成 token 数
            temperature: 温度参数
            top_p: Top-p 采样
            top_k: Top-k 采样

        Returns:
            生成结果列表
        """
        try:
            # 验证参数
            self._validate_params(max_tokens, temperature, top_p, top_k)

            start_time = time.time()

            # 创建请求
            requests = []
            for i, prompt in enumerate(prompts):
                prompt_ids = torch.tensor(self.tokenizer.encode(prompt))
                request = GenerationRequest(
                    prompt=prompt,
                    prompt_token_ids=prompt_ids,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    request_id=f"batch-{int(time.time() * 1000)}-{i}",
                )
                requests.append(request)

            # 批量生成
            sequences = self.engine.generate_batch(requests)

            # 构建响应
            results = []
            total_tokens = 0
            for prompt, sequence in zip(prompts, sequences, strict=False):
                generated_text = self.tokenizer.decode(sequence.generated_token_ids)
                total_tokens += sequence.num_generated_tokens

                results.append(
                    {
                        "request_id": sequence.request_id,
                        "prompt": prompt,
                        "generated_text": generated_text,
                        "num_generated_tokens": sequence.num_generated_tokens,
                        "finish_reason": sequence.finish_reason,
                    }
                )

            elapsed = time.time() - start_time
            self._total_requests += len(prompts)
            self._total_tokens_generated += total_tokens
            self._total_time += elapsed

            logger.info(
                f"Batch request completed: {len(prompts)} prompts, {total_tokens} tokens "
                f"in {elapsed:.2f}s ({total_tokens / elapsed:.1f} tok/s)"
            )

            return results

        except Exception as e:
            logger.error(f"Batch generation failed: {e}")
            raise

    def _validate_params(
        self, max_tokens: int, temperature: float, top_p: float, top_k: int
    ) -> None:
        """验证生成参数"""
        if max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {max_tokens}")
        if max_tokens > 2048:
            raise ValueError(f"max_tokens too large: {max_tokens} (max: 2048)")
        if temperature < 0:
            raise ValueError(f"temperature must be non-negative, got {temperature}")
        if not 0 <= top_p <= 1:
            raise ValueError(f"top_p must be in [0, 1], got {top_p}")
        if top_k < -1:
            raise ValueError(f"top_k must be >= -1, got {top_k}")

    def abort_request(self, request_id: str) -> bool:
        """
        中止请求

        Args:
            request_id: 请求 ID

        Returns:
            是否成功中止
        """
        try:
            self.engine.abort_request(request_id)
            logger.info(f"Request {request_id} aborted")
            return True
        except Exception as e:
            logger.error(f"Failed to abort request {request_id}: {e}")
            return False

    def get_stats(self) -> dict:
        """
        获取服务统计信息

        Returns:
            统计信息字典
        """
        engine_stats = self.engine.get_stats()

        return {
            "engine": engine_stats,
            "service": {
                "total_requests": self._total_requests,
                "total_tokens_generated": self._total_tokens_generated,
                "total_time": self._total_time,
                "avg_tokens_per_second": (
                    self._total_tokens_generated / self._total_time if self._total_time > 0 else 0
                ),
            },
        }

    def reset_stats(self) -> None:
        """重置统计信息"""
        self._total_requests = 0
        self._total_tokens_generated = 0
        self._total_time = 0.0
        logger.info("Stats reset")
