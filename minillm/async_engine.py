"""异步推理引擎

提供线程安全的异步推理能力，通过后台工作线程统一处理所有请求。

架构：
    HTTP 线程 → 请求队列 → 后台工作线程 → Engine → 结果返回

关键特性：
- 线程安全：多个线程可以并发提交请求
- 真正的 Continuous Batching：统一的生成循环处理所有请求
- 支持流式和非流式生成

张量并行下的控制流
------------------
每个 rank 各跑一份 Scheduler，靠"收到的输入序列完全相同"保证调度决策一致。
driver（rank 0）每轮迭代把本轮的指令广播给其它 rank，这是**唯一的同步点**，
必须满足三个约束，否则会挂死在集合通信上：

1. :meth:`_command_tick` 是循环体的第一条语句，且 ``try/except`` 只包
   :meth:`_step`——这样即使某一步抛异常，下一轮的 tick 也一定会执行；
2. HTTP 线程**永不触碰 Scheduler、永不调用集合通信**，所有状态变更都通过
   指令队列（含 abort）交给 worker 线程；
3. :meth:`stop` 投递 ``ShutdownCommand``，由 worker 在广播之后统一退出循环，
   保证所有 rank 在同一轮离开，不会出现"一边退出、一边等 broadcast"。

已知限制：若异常发生在**非 driver** 的 :meth:`_step` 中，driver 仍会停在
下一次 broadcast 上，只能靠 ``init_process_group`` 的超时兜底。
"""

import contextlib
import logging
import threading
import time
from collections.abc import Iterator
from concurrent.futures import Future
from dataclasses import dataclass, field
from queue import Empty, Full, Queue
from threading import Event, Thread
from typing import Any

import torch

from minillm.distributed.comm import broadcast_object, register_collective_thread
from minillm.distributed.commands import (
    AbortRequestCommand,
    AddRequestCommand,
    Command,
    ShutdownCommand,
    command_from_payload,
)
from minillm.distributed.switch import get_tp_context, is_driver, use_tp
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
class TickResult:
    """一轮迭代开始时同步得到的结果

    Attributes:
        shutdown: 是否收到退出指令
        should_step: 本轮是否执行一次生成
    """

    shutdown: bool
    should_step: bool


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
        self._device = engine.device
        self._tp = use_tp()

        # 线程安全的指令队列。
        # 装两类东西：HTTP 线程提交的 PendingRequest，以及 abort/shutdown 指令。
        # 所有状态变更都经由它进入 worker 线程，HTTP 线程不直接改 Scheduler。
        self._request_queue: Queue[PendingRequest | Command] = Queue(maxsize=request_queue_size)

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

        通过投递 ``ShutdownCommand`` 而非直接置事件来停机：worker 会在
        下一轮 tick 里把它广播给所有 rank，保证各 rank 在同一轮退出循环。
        直接置事件会让本 rank 立刻跳出循环，而其它 rank 还停在集合通信上。

        Args:
            timeout: 等待线程退出的超时时间（秒）
        """
        if not self._running:
            logger.warning("AsyncEngine not running")
            self._cleanup_pending_requests()
            return

        logger.info("Stopping AsyncEngine...")

        self._enqueue_command(ShutdownCommand())

        # 等待线程退出（线程在广播出 Shutdown 之后才会真正结束）
        if self._background_thread is not None:
            self._background_thread.join(timeout=timeout)
            if self._background_thread.is_alive():
                logger.warning("Background thread did not exit in time")
            else:
                logger.info("Background thread exited")

        self._running = False
        self._cleanup_pending_requests()

        logger.info("AsyncEngine stopped")

    def wait_for_shutdown(self) -> None:
        """阻塞直到 worker 线程退出。

        供非 driver rank 使用：它们不提供 HTTP 服务，只需要留在 worker 线程里
        参与集合通信，直到 driver 广播出 Shutdown。
        """
        if not self._running:
            return
        self._shutdown_event.wait()

    def abort_request(self, request_id: str) -> None:
        """中止一个请求。

        走指令队列而不是直接调用 ``scheduler.abort_request``：HTTP 线程若在
        worker 正做集合通信时修改调度状态，会让各 rank 立刻分叉。
        """
        self._enqueue_command(AbortRequestCommand(request_id))

    def _enqueue_command(self, command: Command, timeout: float = 5.0) -> bool:
        """把指令投递到队列；队列满时等待，超时则记日志并放弃。"""
        try:
            self._request_queue.put(command, timeout=timeout)
            return True
        except Full:
            logger.error("指令队列已满，投递 %s 失败（worker 可能已卡住）", type(command).__name__)
            return False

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
        1. 每轮迭代先做一次指令同步（张量并行下是唯一的同步点）
        2. 如果有待处理的请求，执行一步生成
        3. 处理完成的请求
        """
        logger.info("Background loop started")

        try:
            # 登记本线程为唯一允许发起集合通信的线程：模型前向必须只由这里驱动，
            # 否则其它 rank 会失去 lockstep（见 comm.register_collective_thread）
            if self._tp:
                register_collective_thread(threading.get_ident())

            # torch.cuda.set_device 只作用于调用线程，而模型前向就跑在本线程里，
            # 所以必须在这里再设一次（主线程那次对这里无效）
            if self._tp:
                ctx = get_tp_context()
                if ctx is not None and ctx.device.startswith("cuda"):
                    torch.cuda.set_device(ctx.device)

            iteration = 0
            while True:
                iteration += 1

                # 绝对不能跳过：try 只包 _step，保证即使 _step 抛异常，
                # 下一轮的 tick 仍然会执行（否则其它 rank 会卡在 broadcast 上）
                tick = self._command_tick()

                if tick.shutdown:
                    break

                # 认领那些绕过 update_from_output 直接进入 finished 的序列（如 abort）
                self._reconcile_finished_requests()

                if not tick.should_step:
                    # 没有请求时短暂休眠，避免空转
                    time.sleep(0.001)
                    continue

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
                    # 把 Shutdown 投回队列，让下一轮 tick 广播出去，
                    # 从而使其它 rank 也能退出，而不是卡到超时
                    if self._tp:
                        self._enqueue_command(ShutdownCommand())

        except Exception as e:
            logger.error(f"Fatal error in background loop: {e}", exc_info=True)

        finally:
            if self._tp:
                # 退出后主线程还要做 barrier / destroy_process_group，解除登记
                register_collective_thread(None)
            self._running = False
            self._shutdown_event.set()
            logger.info("Background loop exited")

    def _command_tick(self) -> TickResult:
        """
        每轮迭代恰好调用一次，是张量并行下唯一的同步点。

        关闭张量并行时退化为"取本地队列 + 判断是否有请求"。
        开启时 driver 先取出并应用自己的指令，然后把本轮指令、应用之后的
        ``should_step`` 与退出标记一起广播；其它 rank 收到后应用同一批指令，
        并校验自己算出的状态与 driver 一致——不一致说明两边已经分叉，必须立刻
        报错，否则接下来一定挂死在集合通信上。
        """
        if not self._tp:
            commands, local_requests = self._drain_local_queue()
            shutdown = self._apply_commands(commands, local_requests)
            return TickResult(shutdown=shutdown, should_step=self._has_pending_requests())

        payload: dict[str, Any] | None = None
        if is_driver():
            commands, local_requests = self._drain_local_queue()
            shutdown = self._apply_commands(commands, local_requests)
            payload = {
                "commands": [command.to_payload() for command in commands],
                "shutdown": shutdown,
                "should_step": self._has_pending_requests(),
            }

        received = broadcast_object(payload, src=0)
        if not isinstance(received, dict):
            raise RuntimeError(f"指令广播返回了非预期类型: {type(received)!r}")

        if is_driver():
            return TickResult(
                shutdown=bool(received["shutdown"]),
                should_step=bool(received["should_step"]),
            )

        commands = [command_from_payload(item) for item in received["commands"]]
        shutdown = self._apply_commands(commands, {})
        should_step = self._has_pending_requests()

        if shutdown != received["shutdown"] or should_step != received["should_step"]:
            raise RuntimeError(
                "张量并行各 rank 的调度状态出现分叉："
                f"本地 should_step={should_step}/shutdown={shutdown}，"
                f"driver should_step={received['should_step']}/shutdown={received['shutdown']}"
            )

        return TickResult(shutdown=shutdown, should_step=should_step)

    def _drain_local_queue(self) -> tuple[list[Command], dict[str, GenerationRequest]]:
        """取出本地队列中的所有项，转成待广播的指令。

        非阻塞，一次处理队列中所有可用的项。本进程提交的原始请求会一并返回，
        driver 应用指令时直接复用该对象（避免无谓地重建请求）。

        Returns:
            (instructions, local_requests)：后者仅在 driver 上非空
        """
        commands: list[Command] = []
        local_requests: dict[str, GenerationRequest] = {}

        while True:
            try:
                item = self._request_queue.get_nowait()
            except Empty:
                break

            if isinstance(item, PendingRequest):
                request_id = item.request.request_id
                self._pending_requests[request_id] = item
                local_requests[request_id] = item.request
                commands.append(AddRequestCommand.from_request(item.request))
                logger.debug(f"Request {request_id} added to scheduler (stream={item.is_stream})")
            else:
                commands.append(item)

        if commands:
            logger.info(f"Processed {len(commands)} items from queue")

        return commands, local_requests

    def _apply_commands(
        self,
        commands: list[Command],
        local_requests: dict[str, GenerationRequest],
    ) -> bool:
        """按顺序应用本轮指令。

        Args:
            commands: 本轮指令
            local_requests: 本进程提交的原始请求（driver 用），follower 传空

        Returns:
            是否收到退出指令
        """
        for command in commands:
            if isinstance(command, ShutdownCommand):
                return True

            if isinstance(command, AbortRequestCommand):
                self.engine.scheduler.abort_request(command.request_id)
                continue

            if isinstance(command, AddRequestCommand):
                request = local_requests.get(command.request_id)
                if request is None:
                    # follower：用广播来的字段重建出与 driver 等价的请求
                    request = command.to_request(self._device)
                self.engine.scheduler.add_request(request)

        return False

    def _reconcile_finished_requests(self) -> None:
        """认领绕过 ``update_from_output`` 直接进入 ``finished`` 的序列。

        ``Scheduler.abort_request`` 会把被中止的序列直接写进
        ``scheduler.finished``，不经过 ``update_from_output``。若不在这里主动
        认领，调用方的 Future / 流式生成器将永远等不到终止信号。

        非 driver rank 没有 ``_pending_requests``，此方法直接返回。
        """
        if not self._pending_requests:
            return

        for request_id in list(self._pending_requests):
            sequence = self.engine.scheduler.finished.get(request_id)
            if sequence is not None:
                self._handle_finished_sequence(sequence)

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
            # 非 driver rank 没有本地调用方，_pending_requests 恒为空，
            # 每个完成的序列都会走到这里——这不是异常，不要刷告警
            if is_driver():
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
