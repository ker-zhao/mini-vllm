"""Inference service wrapper for the Engine."""

import codecs
import logging
import time
import uuid
from collections.abc import Iterator

import torch

from minillm import Engine, SchedulerConfig
from minillm.async_engine import AsyncEngine, StreamEnd
from minillm.distributed.switch import is_driver, use_tp
from minillm.generation.request import GenerationRequest
from minillm.models.base_model import BaseModel
from minillm.scheduler import SchedulingPolicy
from minillm.tokenizer import TokenizerWrapper

logger = logging.getLogger(__name__)


def _stop_prefix_holdback(buffer: list[tuple[int, float]], stop_sequences: list[list[int]]) -> int:
    """计算 buffer 尾部需要扣留、暂不发送的 token 数

    尾部若是某个停止序列的前缀（含完整匹配），就不能立刻发给客户端——
    它可能正是停止序列的开头，而流式一旦发出就收不回来了。
    真正不是停止序列的 token 会在后续轮次里正常发出。

    Args:
        buffer: 待定的 (token_id, logprob) 列表
        stop_sequences: 停止 token 序列列表

    Returns:
        需要扣留的 token 数；无停止序列或尾部不可能构成停止序列时为 0
    """
    if not stop_sequences or not buffer:
        return 0

    token_ids = [token_id for token_id, _ in buffer]
    best = 0
    for stop in stop_sequences:
        # 从长到短找该停止序列的最长前缀匹配
        for k in range(min(len(stop), len(token_ids)), best, -1):
            if token_ids[-k:] == stop[:k]:
                best = k
                break
    return best


class InferenceService:
    """
    推理服务封装

    使用 AsyncEngine 提供线程安全的并发推理能力。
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
        engine = Engine(
            model, scheduler_config=scheduler_config, device=device, model_config=model.config
        )

        # 包装为 AsyncEngine
        self.async_engine = AsyncEngine(engine, tokenizer)
        self.async_engine.start()

        # 统计信息
        self._total_requests = 0
        self._total_tokens_generated = 0
        self._total_time = 0.0

        logger.info(f"InferenceService initialized with max_concurrent={max_concurrent}")
        logger.info(
            "PagedAttention %s",
            "enabled"
            if engine.scheduler.config.enable_paged_attention
            else "disabled (traditional KV cache)",
        )
        logger.info("AsyncEngine started for concurrent request handling")

    def generate(
        self,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = -1,
        stop_sequences: list[list[int]] | None = None,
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
            stop_sequences: 停止 token 序列列表（命中后从输出中剥离）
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
                # 使用 uuid 确保并发场景下的唯一性
                request_id = f"req-{uuid.uuid4().hex[:16]}"

            request = GenerationRequest(
                prompt=prompt,
                prompt_token_ids=prompt_ids,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                stop_sequences=stop_sequences,
                request_id=request_id,
            )

            # 提交到异步引擎并等待结果
            future = self.async_engine.submit_request(request)
            sequence = future.result(timeout=60.0)

            # Decode
            # 用 output_token_ids：停止序列不出现在返回文本里
            generated_text = self.tokenizer.decode(sequence.output_token_ids)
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
            logger.error(f"Generation failed: {e}", exc_info=True)
            raise

    def generate_stream(
        self,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = -1,
        stop_sequences: list[list[int]] | None = None,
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
            stop_sequences: 停止 token 序列列表（命中后从输出中剥离）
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
                # 使用 uuid 确保并发场景下的唯一性
                request_id = f"req-{uuid.uuid4().hex[:16]}"

            request = GenerationRequest(
                prompt=prompt,
                prompt_token_ids=prompt_ids,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                stop_sequences=stop_sequences,
                request_id=request_id,
            )

            # 流式生成
            stop_sequences = request.stop_sequences or []
            # 待定 token：尾部可能构成停止序列，先扣留不发（发出去就收不回来了）
            buffer: list[tuple[int, float]] = []
            token_count = 0  # 已输出给客户端的 token 数
            generated_token_ids: list[int] = []  # 已输出的 token（累积解码回退方案用）
            previous_text = ""  # 已经输出给客户端的文本，用作累积解码的增量基准

            # 检查 tokenizer 是否支持 convert_ids_to_tokens (byte-level)
            has_byte_tokens = hasattr(self.tokenizer.tokenizer, "convert_ids_to_tokens")

            # 为 byte-level tokenizer 初始化增量解码器（O(n) 优化）
            decoder = None
            if has_byte_tokens:
                decoder = codecs.getincrementaldecoder("utf-8")(errors="ignore")

            def decode_token(token_id: int) -> str:
                """增量解码单个 token，返回新增的文本"""
                nonlocal previous_text

                # 取出当前 token 的 byte 表示
                # 注意：Qwen 等 tokenizer 只对普通 token 返回 bytes，
                # 特殊 token（如 <|endoftext|>）返回 str，无法增量解码
                byte_token = None
                if has_byte_tokens and decoder is not None:
                    try:
                        tokens = self.tokenizer.tokenizer.convert_ids_to_tokens([token_id])
                        if tokens and isinstance(tokens[0], bytes):
                            byte_token = tokens[0]
                    except Exception:
                        byte_token = None

                if byte_token is not None:
                    # byte-level 增量解码，O(n) 复杂度，每次只处理新增的 token
                    # final=False: 允许保留不完整的 UTF-8 序列供下次使用
                    token_text = decoder.decode(byte_token, final=False)
                    previous_text += token_text
                    return token_text

                # 特殊 token，或 tokenizer 返回 str 形式（如 Qwen3.5）：
                # 回退到累积解码，避免流式输出丢失全部内容
                current_text = self.tokenizer.decode(generated_token_ids)
                if current_text.startswith(previous_text):
                    token_text = current_text[len(previous_text) :]
                else:
                    # 两条解码路径结果不一致（罕见）：本轮不输出，
                    # 避免把整段历史文本当作增量重复推送
                    token_text = ""
                previous_text = current_text
                return token_text

            def emit_token(token_id: int, logprob: float) -> dict | None:
                """输出一个 token；解码为空（如 EOS）时不产生 chunk"""
                nonlocal token_count
                token_count += 1
                generated_token_ids.append(token_id)
                token_text = decode_token(token_id)
                if not token_text:
                    return None
                return {
                    "request_id": request_id,
                    "token_id": token_id,
                    "token_text": token_text,
                    "logprob": logprob,
                    "index": token_count - 1,
                    "finish_reason": None,
                }

            # 提交到异步引擎并迭代结果
            finish_reason: str | None = None
            num_generated_tokens = 0
            for event in self.async_engine.submit_stream_request(request):
                if isinstance(event, StreamEnd):
                    # 结束标记：取调度器判定的真实完成原因（与非流式一致）
                    finish_reason = event.finish_reason
                    num_generated_tokens = event.num_generated_tokens
                    # num_output_tokens 是进入文本的 token 数：
                    # 只补发其中尚未输出的部分，其余（停止序列）只计数不输出
                    leftover = max(0, event.num_output_tokens - token_count)
                    for token_id, logprob in buffer[:leftover]:
                        chunk = emit_token(token_id, logprob)
                        if chunk is not None:
                            yield chunk
                    buffer.clear()
                    break

                buffer.append(event)

                # 只输出确定不属于停止序列的 token
                ready = len(buffer) - _stop_prefix_holdback(buffer, stop_sequences)
                while ready > 0:
                    token_id, logprob = buffer.pop(0)
                    ready -= 1
                    chunk = emit_token(token_id, logprob)
                    if chunk is not None:
                        yield chunk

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
            # num_generated_tokens 含停止序列（它们确实被模型生成了，与非流式一致）；
            # 流式异常终止时拿不到该值，回退到已输出的 token 数
            elapsed = time.time() - start_time
            generated_tokens = num_generated_tokens or token_count
            self._total_requests += 1
            self._total_tokens_generated += generated_tokens
            self._total_time += elapsed

            yield {
                "request_id": request_id,
                "token_id": None,
                "token_text": "",
                "logprob": None,
                "index": token_count,
                "finish_reason": finish_reason or "length",
                "stats": {
                    "num_prompt_tokens": len(prompt_ids),
                    "num_generated_tokens": generated_tokens,
                    "elapsed_time": elapsed,
                    "tokens_per_second": generated_tokens / elapsed if elapsed > 0 else 0,
                },
            }

            logger.info(
                f"Stream request {request_id} completed: "
                f"{generated_tokens} tokens in {elapsed:.2f}s"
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
        stop_sequences: list[list[int]] | None = None,
    ) -> list[dict]:
        """
        批量生成

        Args:
            prompts: 输入文本列表
            max_tokens: 最大生成 token 数
            temperature: 温度参数
            top_p: Top-p 采样
            top_k: Top-k 采样
            stop_sequences: 停止 token 序列列表（命中后从输出中剥离）

        Returns:
            生成结果列表
        """
        try:
            # 验证参数
            self._validate_params(max_tokens, temperature, top_p, top_k)

            start_time = time.time()

            # 创建请求并提交到异步引擎
            futures = []
            batch_id = uuid.uuid4().hex[:12]
            for i, prompt in enumerate(prompts):
                prompt_ids = torch.tensor(self.tokenizer.encode(prompt))
                request = GenerationRequest(
                    prompt=prompt,
                    prompt_token_ids=prompt_ids,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    stop_sequences=stop_sequences,
                    request_id=f"batch-{batch_id}-{i}",
                )
                future = self.async_engine.submit_request(request)
                futures.append((prompt, future))

            # 等待所有结果
            results = []
            total_tokens = 0
            for prompt, future in futures:
                sequence = future.result(timeout=60.0)
                generated_text = self.tokenizer.decode(sequence.output_token_ids)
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
        请求中止一个请求。

        走 AsyncEngine 的指令队列而不是直接改 Scheduler：HTTP 线程若在 worker
        正做集合通信时修改调度状态，张量并行下会让各 rank 立刻分叉。
        真正的中止由 worker 线程在下一轮同步点执行，因此本方法返回的是
        **指令是否成功入队**，不是"已经中止完成"。

        被中止的请求会以 finish_reason='aborted' 完成，调用方即使拿不到
        中止结果也能正常收到终止信号。

        Args:
            request_id: 请求 ID

        Returns:
            中止指令是否成功入队
        """
        try:
            self.async_engine.abort_request(request_id)
            logger.info(f"Request {request_id} abort requested")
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
        async_stats = self.async_engine.get_stats()

        return {
            "engine": async_stats["engine"],
            "async": async_stats["async"],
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

    def wait_until_shutdown(self) -> None:
        """等待 driver 广播退出指令。

        供非 driver rank 使用：它们不提供 HTTP 服务，只需留在后台线程里参与
        集合通信，直到 driver 广播出 Shutdown。
        """
        self.async_engine.wait_for_shutdown()

    def shutdown(self, timeout: float = 10.0) -> None:
        """关闭推理服务

        driver 主动发起停机（投递 Shutdown 指令，由 worker 广播给所有 rank，
        保证各 rank 在同一轮退出）；非 driver 不能主动发起，只能在广播点等待，
        否则会在其它 rank 还停在集合通信上时提前退出。

        Args:
            timeout: 等待异步引擎停止的超时时间（秒）
        """
        logger.info("Shutting down InferenceService...")

        if use_tp() and not is_driver():
            self.async_engine.wait_for_shutdown()
        else:
            self.async_engine.stop(timeout=timeout)

        logger.info("InferenceService shut down")

    def __del__(self):
        """析构函数，确保清理资源

        只做本地清理：process group 的销毁必须由主线程在显式 shutdown 路径上
        完成——解释器退出时 ``__del__`` 可能从任意线程触发，此时销毁进程组会让
        仍在集合通信中的 rank 崩溃。
        """
        try:
            if hasattr(self, "async_engine") and self.async_engine._running:
                self.async_engine.stop(timeout=5.0)
        except Exception:
            pass  # 忽略清理错误
