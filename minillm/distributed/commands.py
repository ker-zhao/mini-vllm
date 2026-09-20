"""张量并行下由 driver 广播给其它 rank 的指令。

控制流设计（见 ``AsyncEngine._command_tick``）：
所有 rank 各跑一份自己的 Scheduler，靠"收到的输入序列完全相同"保证调度决策
一致。driver（rank 0）每轮迭代把本轮要执行的指令广播出去，其它 rank 应用同一
序列的指令，从而与 driver 保持逐位一致。

因此指令里必须携带**所有会影响调度结果的状态**，尤其是：
- ``request_id``：driver 生成后广播，其它 rank 不能各自生成 uuid
- ``arrival_time`` / ``priority``：参与 FCFS/Priority 的排序，必须用同一个值
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from minillm.generation.request import GenerationRequest

__all__ = [
    "AddRequestCommand",
    "AbortRequestCommand",
    "ShutdownCommand",
    "Command",
]


@dataclass
class AddRequestCommand:
    """新增一个生成请求。

    字段与 :class:`~minillm.generation.request.GenerationRequest` 一一对应，
    但 ``prompt_token_ids`` 用 list 承载，避免依赖 tensor 的跨进程序列化行为。
    """

    request_id: str
    prompt: str
    prompt_token_ids: list[int] | None
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int
    stop_sequences: list[list[int]] | None
    arrival_time: float
    priority: int

    @classmethod
    def from_request(cls, request: GenerationRequest) -> "AddRequestCommand":
        """从 driver 本地的请求对象构造指令"""
        token_ids = request.prompt_token_ids
        token_list = None if token_ids is None else [int(t) for t in token_ids.tolist()]

        return cls(
            request_id=request.request_id,
            prompt=request.prompt,
            prompt_token_ids=token_list,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
            stop_sequences=request.stop_sequences,
            arrival_time=request.arrival_time,
            priority=request.priority,
        )

    def to_request(self, device: str | None = None) -> GenerationRequest:
        """在 follower rank 上重建出与 driver 等价的请求对象"""
        token_ids = None
        if self.prompt_token_ids is not None:
            token_ids = torch.tensor(self.prompt_token_ids, dtype=torch.long, device=device)

        return GenerationRequest(
            prompt=self.prompt,
            prompt_token_ids=token_ids,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            stop_sequences=self.stop_sequences,
            request_id=self.request_id,
            arrival_time=self.arrival_time,
            priority=self.priority,
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "kind": "add_request",
            "request_id": self.request_id,
            "prompt": self.prompt,
            "prompt_token_ids": self.prompt_token_ids,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "stop_sequences": self.stop_sequences,
            "arrival_time": self.arrival_time,
            "priority": self.priority,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "AddRequestCommand":
        return cls(
            request_id=payload["request_id"],
            prompt=payload["prompt"],
            prompt_token_ids=payload["prompt_token_ids"],
            max_tokens=payload["max_tokens"],
            temperature=payload["temperature"],
            top_p=payload["top_p"],
            top_k=payload["top_k"],
            stop_sequences=payload["stop_sequences"],
            arrival_time=payload["arrival_time"],
            priority=payload["priority"],
        )


@dataclass
class AbortRequestCommand:
    """中止一个请求。

    必须走指令广播而不是 HTTP 线程直接改 Scheduler —— 否则 driver 可能在其它
    rank 正做集合通信时改变自己的调度状态，导致各 rank 立即分叉。
    """

    request_id: str

    def to_payload(self) -> dict[str, Any]:
        return {"kind": "abort_request", "request_id": self.request_id}

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "AbortRequestCommand":
        return cls(request_id=payload["request_id"])


@dataclass
class ShutdownCommand:
    """要求所有 rank 退出生成循环。

    由 driver 投递、随指令广播发出，保证所有 rank 在**同一轮**离开循环，
    避免某个 rank 提前退出后其它 rank 卡在集合通信上。
    """

    def to_payload(self) -> dict[str, Any]:
        return {"kind": "shutdown"}

    @classmethod
    def from_payload(cls, _payload: dict[str, Any]) -> "ShutdownCommand":
        return cls()


Command = AddRequestCommand | AbortRequestCommand | ShutdownCommand

_PAYLOAD_PARSERS: dict[str, Callable[[dict[str, Any]], Command]] = {
    "add_request": AddRequestCommand.from_payload,
    "abort_request": AbortRequestCommand.from_payload,
    "shutdown": ShutdownCommand.from_payload,
}


def command_from_payload(payload: dict[str, Any]) -> Command:
    """把广播收到的 payload 还原成指令对象"""
    kind = payload.get("kind")
    if not isinstance(kind, str):
        raise ValueError(f"指令缺少合法的 kind 字段: {kind!r}")

    parser = _PAYLOAD_PARSERS.get(kind)
    if parser is None:
        raise ValueError(f"无法识别的指令类型: {kind!r}")
    return parser(payload)
