"""第 8/8 步：InferenceService —— 文本 ↔ token 与流式增量

前置阅读：async_engine.py

本层负责三件事，且只负责这三件事：

- **tokenize / decode**：文本 ↔ token；
- **流式增量解码**（见 :mod:`minivllm.streaming`）；
- **统计**：请求数、生成 token 数、耗时。

调度、批次、KV cache 都在 Engine 之下；HTTP 协议映射在 `server/routes.py`。

不变量：
  1. 一次请求的 tokenize 只发生一次（`_make_request`），采样参数直接透传
  2. 流式输出的增量解码与 stop 前缀扣留在 `streaming.py`，这里只管调度顺序
"""

import logging
import time
import uuid

import torch

from minivllm.async_engine import AsyncEngine, StreamEnd
from minivllm.distributed.switch import is_driver, use_tp
from minivllm.engine import Engine
from minivllm.models.base_model import BaseModel
from minivllm.scheduler import SchedulerConfig, SchedulingPolicy
from minivllm.sequence import GenerationRequest, Sequence
from minivllm.streaming import IncrementalDecoder, stop_prefix_holdback
from minivllm.tokenizer import TokenizerWrapper

logger = logging.getLogger(__name__)


class InferenceService:
    """线程安全的推理服务（HTTP 层唯一入口）。"""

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
        self.tokenizer = tokenizer
        self._stats = {"requests": 0, "tokens": 0, "seconds": 0.0}

        config = SchedulerConfig(
            max_num_seqs=max_concurrent,
            max_model_len=max_model_len,
            max_num_batched_tokens=max_num_batched_tokens,
            policy=SchedulingPolicy(scheduling_policy.lower()),
            eos_token_id=tokenizer.eos_token_id,
        )
        engine = Engine(model, scheduler_config=config, device=device, model_config=model.config)

        self.async_engine = AsyncEngine(engine)
        self.async_engine.start()

        logger.info(
            "InferenceService ready: max_concurrent=%d, paged_attention=%s",
            max_concurrent,
            engine.scheduler.block_manager is not None,
        )

    @property
    def model(self) -> BaseModel:
        return self.async_engine.engine.model

    # ---- 非流式 ----------------------------------------------------------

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
        """生成一段文本，返回结果字典。"""
        start = time.time()
        sequence = self._run(
            self._make_request(
                prompt, max_tokens, temperature, top_p, top_k, stop_sequences, request_id
            )
        )
        elapsed = time.time() - start
        self._record(sequence, elapsed)

        return {
            "request_id": sequence.request_id,
            "prompt": prompt,
            "generated_text": self.tokenizer.decode(sequence.output_token_ids),
            "num_prompt_tokens": sequence.num_prompt_tokens,
            "num_generated_tokens": sequence.num_generated_tokens,
            "finish_reason": sequence.finish_reason,
            "elapsed_time": elapsed,
            "tokens_per_second": sequence.num_generated_tokens / elapsed if elapsed > 0 else 0,
        }

    def generate_batch(
        self,
        prompts: list[str],
        max_tokens: int = 128,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = -1,
        stop_sequences: list[list[int]] | None = None,
    ) -> list[dict]:
        """批量生成；所有 prompt 共享同一个 continuous batching 批次。"""
        start = time.time()
        requests = [
            self._make_request(prompt, max_tokens, temperature, top_p, top_k, stop_sequences, None)
            for prompt in prompts
        ]
        sequences = [self._run(request) for request in requests]
        elapsed = time.time() - start
        for sequence in sequences:
            self._record(sequence, 0.0)
        self._stats["seconds"] += elapsed

        return [
            {
                "request_id": sequence.request_id,
                "prompt": prompt,
                "generated_text": self.tokenizer.decode(sequence.output_token_ids),
                "num_prompt_tokens": sequence.num_prompt_tokens,
                "num_generated_tokens": sequence.num_generated_tokens,
                "finish_reason": sequence.finish_reason,
            }
            for prompt, sequence in zip(prompts, sequences, strict=True)
        ]

    # ---- 流式 ------------------------------------------------------------

    def generate_stream(
        self,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = -1,
        stop_sequences: list[list[int]] | None = None,
        request_id: str | None = None,
    ):
        """逐 token 产出增量文本。

        Yields:
            dict：普通 token 带 `token_text`；最后一项带 `finish_reason` 与 `stats`
        """
        start = time.time()
        request = self._make_request(
            prompt, max_tokens, temperature, top_p, top_k, stop_sequences, request_id
        )
        stops = request.stop_sequences or []

        decoder = IncrementalDecoder(self.tokenizer)
        buffer: list[tuple[int, float]] = []
        emitted_ids: list[int] = []
        finish_reason: str | None = None
        num_generated_tokens = 0

        def emit(token_id: int, logprob: float) -> dict | None:
            emitted_ids.append(token_id)
            text = decoder.decode(token_id, emitted_ids)
            if not text:
                return None
            return {
                "request_id": request.request_id,
                "token_id": token_id,
                "token_text": text,
                "logprob": logprob,
                "index": len(emitted_ids) - 1,
                "finish_reason": None,
            }

        for event in self.async_engine.submit_stream_request(request):
            if isinstance(event, StreamEnd):
                finish_reason = event.finish_reason
                num_generated_tokens = event.num_generated_tokens
                # 补发扣留的部分；num_output_tokens 不含停止序列
                leftover = max(0, event.num_output_tokens - len(emitted_ids))
                for token_id, logprob in buffer[:leftover]:
                    chunk = emit(token_id, logprob)
                    if chunk is not None:
                        yield chunk
                buffer.clear()
                break

            buffer.append(event)
            ready = len(buffer) - stop_prefix_holdback(buffer, stops)
            while ready > 0:
                token_id, logprob = buffer.pop(0)
                ready -= 1
                chunk = emit(token_id, logprob)
                if chunk is not None:
                    yield chunk

        tail = decoder.flush()
        if tail:
            yield {
                "request_id": request.request_id,
                "token_id": None,
                "token_text": tail,
                "logprob": None,
                "index": len(emitted_ids),
                "finish_reason": None,
            }

        elapsed = time.time() - start
        generated = num_generated_tokens or len(emitted_ids)
        self._stats["requests"] += 1
        self._stats["tokens"] += generated
        self._stats["seconds"] += elapsed

        yield {
            "request_id": request.request_id,
            "token_id": None,
            "token_text": "",
            "logprob": None,
            "index": len(emitted_ids),
            "finish_reason": finish_reason or "length",
            "stats": {
                "num_prompt_tokens": request.num_prompt_tokens,
                "num_generated_tokens": generated,
                "elapsed_time": elapsed,
                "tokens_per_second": generated / elapsed if elapsed > 0 else 0,
            },
        }

    # ---- 生命周期与统计 --------------------------------------------------

    def abort_request(self, request_id: str) -> bool:
        """请求中止；返回中止指令是否成功入队（真正执行在 worker 线程）。"""
        try:
            self.async_engine.abort_request(request_id)
            return True
        except Exception as exc:
            logger.error("中止 %s 失败: %s", request_id, exc)
            return False

    def get_stats(self) -> dict:
        engine_stats = self.async_engine.get_stats()
        seconds = self._stats["seconds"]
        return {
            "engine": engine_stats["engine"],
            "service": {
                "total_requests": self._stats["requests"],
                "total_tokens_generated": self._stats["tokens"],
                "total_time": seconds,
                "avg_tokens_per_second": self._stats["tokens"] / seconds if seconds > 0 else 0,
            },
        }

    def reset_stats(self) -> None:
        self._stats = {"requests": 0, "tokens": 0, "seconds": 0.0}

    def health(self) -> dict:
        return {"status": "healthy", "device": self.async_engine.engine.device}

    def wait_until_shutdown(self) -> None:
        """非 driver rank：停留在 worker 线程里参与集合通信，直到 driver 广播退出。"""
        self.async_engine.wait_for_shutdown()

    def shutdown(self, timeout: float = 10.0) -> None:
        if use_tp() and not is_driver():
            self.async_engine.wait_for_shutdown()
        else:
            self.async_engine.stop(timeout=timeout)

    # ---- 内部 ------------------------------------------------------------

    def _make_request(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        stop_sequences: list[list[int]] | None,
        request_id: str | None,
    ) -> GenerationRequest:
        """tokenize + 组装请求（唯一的构造点）。"""
        return GenerationRequest(
            prompt=prompt,
            prompt_token_ids=torch.tensor(self.tokenizer.encode(prompt)),
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            stop_sequences=stop_sequences,
            request_id=request_id or str(uuid.uuid4()),
        )

    def _run(self, request: GenerationRequest) -> Sequence:
        return self.async_engine.submit_request(request).result(timeout=60.0)

    def _record(self, sequence: Sequence, elapsed: float) -> None:
        self._stats["requests"] += 1
        self._stats["tokens"] += sequence.num_generated_tokens
        self._stats["seconds"] += elapsed
