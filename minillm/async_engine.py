"""异步推理引擎

提供线程安全的异步推理能力，通过后台工作线程统一处理所有请求。

架构：
    HTTP 线程 → 请求队列 → 后台工作线程 → Engine → 结果返回

关键特性：
- 线程安全：多个线程可以并发提交请求
- 真正的 Continuous Batching：统一的生成循环处理所有请求
- 支持流式和非流式生成
"""

import contextlib
import logging
import time
from collections.abc import Iterator
from concurrent.futures import Future
from dataclasses import dataclass, field
from queue import Empty, Queue
from threading import Event, Thread

from minillm.engine import Engine
from minillm.generation.request import GenerationRequest
from minillm.generation.sequence import Sequence
from minillm.tokenizer import TokenizerWrapper

logger = logging.getLogger(__name__)


@dataclass
class PendingRequest:
    """待处理请求的包装

    Attributes:
        request: 生成请求
        result_future: 非流式请求的结果 Future
        result_queue: 流式请求的结果队列
        is_stream: 是否为流式请求
        submitted_time: 请求提交时间
    """

    request: GenerationRequest
    result_future: Future[Sequence] | None = None
    result_queue: Queue | None = None
    is_stream: bool = False
    submitted_time: float = field(default_factory=time.time)

    # `is_stream` 决定 result_queue / result_future 中哪一个被初始化，
    # 下面的方法把这一不变式集中到一处，避免每个调用点各自判空。

    def put_stream(self, item: object) -> None:
        """流式请求：向结果队列投递一项（token、StreamEnd 或异常）"""
        if self.result_queue is None:
            raise RuntimeError("result_queue is not initialized (not a stream request)")
        self.result_queue.put(item)

    def set_future_result(self, sequence: Sequence) -> None:
        """非流式请求：设置结果"""
        if self.result_future is None:
            raise RuntimeError("result_future is not initialized (not a non-stream request)")
        self.result_future.set_result(sequence)

    def set_future_exception(self, error: BaseException) -> None:
        """非流式请求：设置失败的异常"""
        if self.result_future is None:
            raise RuntimeError("result_future is not initialized (not a non-stream request)")
        self.result_future.set_exception(error)


@dataclass(frozen=True)
class StreamEnd:
    """流式请求的结束标记

    作为结果的最后一项放入 result_queue，携带调度器判定的真实完成原因，
    避免调用方只能拿到一个不带信息的终止信号。

    Attributes:
        finish_reason: 完成原因（eos/stop_token/max_tokens/length/aborted）
        num_generated_tokens: 模型实际生成的 token 数（含停止序列）。
            用于统计与 completion_tokens——停止序列确实被模型生成了。
        num_output_tokens: 进入文本输出的 token 数（不含停止序列）。
            调用方据此校正在途数据，丢弃属于停止序列的 token。
    """

    finish_reason: str | None = None
    num_generated_tokens: int = 0
    num_output_tokens: int = 0


class AsyncEngine:
    """异步推理引擎

    封装同步 Engine，提供线程安全的异步推理能力。

    使用示例：
        async_engine = AsyncEngine(engine, tokenizer)
        async_engine.start()

        # 非流式
        future = async_engine.submit_request(request)
        sequence = future.result()

        # 流式
        for item in async_engine.submit_stream_request(request):
            if isinstance(item, StreamEnd):
                print("finish_reason:", item.finish_reason)
                break
            token_id, logprob = item
            print(token_id)

        async_engine.stop()
    """

    def __init__(
        self,
        engine: Engine,
        tokenizer: TokenizerWrapper,
        request_queue_size: int = 100,
    ):
        """初始化异步引擎

        Args:
            engine: 同步推理引擎
            tokenizer: Tokenizer（用于流式解码）
            request_queue_size: 请求队列最大长度
        """
        self.engine = engine
        self.tokenizer = tokenizer

        # 线程安全的请求队列
        self._request_queue: Queue[PendingRequest] = Queue(maxsize=request_queue_size)

        # 正在处理的请求 {request_id: PendingRequest}
        self._pending_requests: dict[str, PendingRequest] = {}

        # 后台工作线程
        self._background_thread: Thread | None = None
        self._shutdown_event = Event()
        self._running = False

        logger.info(f"AsyncEngine initialized with queue_size={request_queue_size}")

    def start(self) -> None:
        """启动后台工作线程"""
        if self._running:
            logger.warning("AsyncEngine already running")
            return

        self._shutdown_event.clear()
        self._running = True

        self._background_thread = Thread(
            target=self._background_loop,
            name="AsyncEngine-Worker",
            daemon=True,
        )
        self._background_thread.start()

        logger.info("AsyncEngine started")

    def stop(self, timeout: float = 10.0) -> None:
        """停止后台工作线程

        Args:
            timeout: 等待线程退出的超时时间（秒）
        """
        if not self._running:
            logger.warning("AsyncEngine not running")
            return

        logger.info("Stopping AsyncEngine...")

        # 发出停止信号
        self._shutdown_event.set()
        self._running = False

        # 等待线程退出
        if self._background_thread is not None:
            self._background_thread.join(timeout=timeout)
            if self._background_thread.is_alive():
                logger.warning("Background thread did not exit in time")
            else:
                logger.info("Background thread exited")

        # 清理未完成的请求
        self._cleanup_pending_requests()

        logger.info("AsyncEngine stopped")

    def submit_request(
        self,
        request: GenerationRequest,
        timeout: float | None = None,
    ) -> Future[Sequence]:
        """提交非流式请求

        Args:
            request: 生成请求
            timeout: 放入队列的超时时间（秒），None 表示阻塞等待

        Returns:
            Future[Sequence]: 可以通过 future.result() 获取结果

        Raises:
            RuntimeError: 如果引擎未启动
            queue.Full: 如果队列已满且超时
        """
        if not self._running:
            raise RuntimeError("AsyncEngine is not running. Call start() first.")

        # 检查后台线程是否存活
        if self._background_thread is None or not self._background_thread.is_alive():
            raise RuntimeError(
                f"Background thread is not alive: "
                f"exists={self._background_thread is not None}, "
                f"alive={self._background_thread.is_alive() if self._background_thread else False}"
            )

        # 创建 Future
        result_future: Future[Sequence] = Future()

        # 创建待处理请求
        pending_request = PendingRequest(
            request=request,
            result_future=result_future,
            is_stream=False,
        )

        # 放入队列
        try:
            self._request_queue.put(pending_request, timeout=timeout)
            logger.debug(f"Request {request.request_id} submitted (non-stream)")
        except Exception as e:
            result_future.set_exception(e)
            raise

        return result_future

    def submit_stream_request(
        self,
        request: GenerationRequest,
        timeout: float | None = None,
    ) -> Iterator[tuple[int, float] | StreamEnd]:
        """提交流式请求

        Args:
            request: 生成请求
            timeout: 放入队列的超时时间（秒），None 表示阻塞等待

        Yields:
            (token_id, logprob) 元组；最后一项是 StreamEnd，携带真实完成原因

        Raises:
            RuntimeError: 如果引擎未启动
            queue.Full: 如果队列已满且超时
        """
        if not self._running:
            raise RuntimeError("AsyncEngine is not running. Call start() first.")

        # 创建结果队列
        result_queue: Queue = Queue()

        # 创建待处理请求
        pending_request = PendingRequest(
            request=request,
            result_queue=result_queue,
            is_stream=True,
        )

        # 放入队列
        self._request_queue.put(pending_request, timeout=timeout)
        logger.debug(f"Request {request.request_id} submitted (stream)")

        # 返回生成器，从结果队列读取
        while True:
            item = result_queue.get()  # 阻塞等待

            if isinstance(item, StreamEnd):  # 结束标记
                yield item
                break

            if isinstance(item, Exception):  # 错误
                raise item

            yield item

    def _background_loop(self) -> None:
        """后台工作线程的主循环

        核心逻辑：
        1. 从队列取出新请求（非阻塞）
        2. 如果有待处理的请求，执行一步生成
        3. 处理完成的请求
        """
        logger.info("Background loop started")

        try:
            iteration = 0
            while not self._shutdown_event.is_set():
                iteration += 1

                # 1. 处理新请求
                self._process_new_requests()

                # 2. 如果有待处理的请求，执行一步生成
                if self._has_pending_requests():
                    if iteration % 100 == 1:  # 每100次循环记录一次
                        logger.debug(
                            f"Background loop iteration {iteration}: "
                            f"pending_requests={len(self._pending_requests)}"
                        )
                    try:
                        self._step()
                    except Exception as e:
                        logger.error(f"Error in generation step: {e}", exc_info=True)
                        # 通知所有待处理的请求失败
                        self._fail_all_pending_requests(e)
                else:
                    # 没有请求时短暂休眠，避免空转
                    time.sleep(0.001)

        except Exception as e:
            logger.error(f"Fatal error in background loop: {e}", exc_info=True)

        finally:
            logger.info("Background loop exited")

    def _process_new_requests(self) -> None:
        """从队列取出新请求并添加到 Engine

        非阻塞，一次处理队列中所有可用的请求
        """
        processed_count = 0
        while not self._shutdown_event.is_set():
            try:
                # 非阻塞获取
                pending_request = self._request_queue.get_nowait()
                processed_count += 1

                # 添加到 Engine 的 scheduler
                self.engine.scheduler.add_request(pending_request.request)

                # 记录到待处理请求
                request_id = pending_request.request.request_id
                self._pending_requests[request_id] = pending_request

                logger.debug(
                    f"Request {request_id} added to scheduler "
                    f"(stream={pending_request.is_stream})"
                )

            except Empty:
                # 队列为空，退出
                break

            except Exception as e:
                logger.error(f"Error processing new request: {e}", exc_info=True)

        if processed_count > 0:
            logger.info(f"Processed {processed_count} new requests from queue")

    def _has_pending_requests(self) -> bool:
        """检查是否有待处理的请求"""
        has_requests = self.engine.scheduler.has_unfinished_requests()
        # 如果 scheduler 说没有，但我们的字典里还有，记录警告
        if not has_requests and len(self._pending_requests) > 0:
            logger.warning(
                f"Scheduler reports no unfinished requests, but we have "
                f"{len(self._pending_requests)} pending requests in dict"
            )
        return has_requests

    def _step(self) -> None:
        """执行一步统一的生成

        关键：只执行一次，处理所有请求的批次
        """
        logger.debug(
            f"[AsyncEngine._step] Before schedule - "
            f"pending_requests={len(self._pending_requests)}, "
            f"waiting={len(self.engine.scheduler.waiting)}, "
            f"running={len(self.engine.scheduler.running)}"
        )

        # 调度
        sched_output = self.engine.scheduler.schedule()

        if sched_output.is_empty:
            logger.error(
                f"[AsyncEngine._step] ⚠️ Scheduler returned EMPTY output! "
                f"This should NOT happen if has_unfinished_requests() is True. "
                f"State: waiting={len(self.engine.scheduler.waiting)}, "
                f"running={len(self.engine.scheduler.running)}, "
                f"pending_requests={len(self._pending_requests)}"
            )
            # 打印详细状态
            if len(self.engine.scheduler.waiting) > 0:
                logger.error(
                    f"[AsyncEngine._step] Waiting requests: "
                    f"{[req.request_id for req in self.engine.scheduler.waiting]}"
                )
            if len(self.engine.scheduler.running) > 0:
                logger.error(
                    f"[AsyncEngine._step] Running requests: "
                    f"{list(self.engine.scheduler.running.keys())}"
                )
            return

        logger.debug(
            f"[AsyncEngine._step] Scheduled {len(sched_output.scheduled_requests)} requests, "
            f"ignored={len(sched_output.ignored_requests)}"
        )

        # 准备运行中的序列
        running_sequences = {
            req_id: seq for req_id, (req, seq) in self.engine.scheduler.running.items()
        }

        # 执行模型（关键：只执行一次，处理所有请求的批次）
        model_output = self.engine.model_runner.execute_model(sched_output, running_sequences)

        # 更新状态
        finished = self.engine.scheduler.update_from_output(sched_output, model_output)

        if len(finished) > 0:
            logger.debug(
                f"[AsyncEngine._step] {len(finished)} requests finished: "
                f"{[seq.request_id for seq in finished]}"
            )

        # 处理流式请求的增量输出
        self._handle_stream_outputs(model_output)

        # 处理完成的请求
        for seq in finished:
            self._handle_finished_sequence(seq)

    def _handle_stream_outputs(self, model_output) -> None:
        """处理流式请求的增量输出

        Args:
            model_output: ModelRunnerOutput，包含本步生成的 token
        """
        for request_id, token_id in model_output.sampled_token_ids.items():
            # 检查是否为流式请求
            pending = self._pending_requests.get(request_id)
            if pending is None or not pending.is_stream:
                continue

            # 获取 logprob
            logprob = model_output.logprobs.get(request_id, 0.0)

            # 放入结果队列
            try:
                pending.put_stream((token_id, logprob))
            except Exception as e:
                logger.error(f"Error putting token to result queue for {request_id}: {e}")

    def _handle_finished_sequence(self, seq: Sequence) -> None:
        """处理完成的请求

        Args:
            seq: 完成的序列
        """
        request_id = seq.request_id
        pending = self._pending_requests.pop(request_id, None)

        if pending is None:
            logger.warning(f"Finished sequence {request_id} not found in pending")
            return

        elapsed = time.time() - pending.submitted_time

        if pending.is_stream:
            # 流式请求：发送带完成原因的结束标记
            try:
                pending.put_stream(
                    StreamEnd(
                        finish_reason=seq.finish_reason,
                        num_generated_tokens=seq.num_generated_tokens,
                        num_output_tokens=seq.num_output_tokens,
                    )
                )
                logger.debug(f"Stream request {request_id} completed in {elapsed:.2f}s")
            except Exception as e:
                logger.error(f"Error sending end marker for {request_id}: {e}")
        else:
            # 非流式请求：设置 Future 结果
            try:
                pending.set_future_result(seq)
                logger.debug(f"Non-stream request {request_id} completed in {elapsed:.2f}s")
            except Exception as e:
                logger.error(f"Error setting future result for {request_id}: {e}")

    def _fail_all_pending_requests(self, error: Exception) -> None:
        """通知所有待处理的请求失败

        Args:
            error: 错误异常
        """
        for _request_id, pending in list(self._pending_requests.items()):
            if pending.is_stream:
                with contextlib.suppress(Exception):
                    pending.put_stream(error)
                    pending.put_stream(StreamEnd())
            else:
                with contextlib.suppress(Exception):
                    pending.set_future_exception(error)

        self._pending_requests.clear()
        logger.warning(f"Failed all pending requests due to: {error}")

    def _cleanup_pending_requests(self) -> None:
        """清理未完成的请求"""
        if not self._pending_requests:
            return

        error = RuntimeError("AsyncEngine stopped with pending requests")

        for _request_id, pending in self._pending_requests.items():
            if pending.is_stream:
                with contextlib.suppress(Exception):
                    pending.put_stream(error)
                    pending.put_stream(StreamEnd())
            else:
                with contextlib.suppress(Exception):
                    pending.set_future_exception(error)

        count = len(self._pending_requests)
        self._pending_requests.clear()
        logger.warning(f"Cleaned up {count} pending requests")

    def get_stats(self) -> dict:
        """获取统计信息

        Returns:
            统计信息字典
        """
        engine_stats = self.engine.get_stats()

        return {
            "engine": engine_stats,
            "async": {
                "queue_size": self._request_queue.qsize(),
                "pending_requests": len(self._pending_requests),
                "is_running": self._running,
            },
        }
