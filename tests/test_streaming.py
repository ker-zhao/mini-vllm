"""流式输出测试

覆盖 generate_stream 的增量解码与完成原因传递。

回归背景 1（文本重复）：Qwen 的 byte-level tokenizer 只对普通 token 返回 bytes，
特殊 token（如 <|endoftext|>）返回 str。旧实现只在累积解码回退分支里维护
previous_text，字节增量解码分支不更新它，导致回退时把整段已输出文本当作增量再次推送。

回归背景 2（finish_reason 失真）：AsyncEngine 过去用裸 None 作为流式结束标记，
调度器判定的完成原因传不出来，generate_stream 只能硬编码 "length"，
与非流式响应的 finish_reason 不一致。
"""

from queue import Queue

import torch

from minillm.async_engine import AsyncEngine, PendingRequest, StreamEnd
from minillm.sequence import GenerationRequest, Sequence
from minillm.service.inference_service import InferenceService

# 模拟 Qwen byte-level tokenizer 的词表：普通 token 是 bytes，特殊 token 是 str
_VOCAB = {
    10: b"\xe4\xb8\xad",  # 中
    11: b"\xe5\x9b\xbd",  # 国
    12: b"\xef\xbc\x8c",  # ，
    13: b"\xe5\x8c\x97",  # 北
    14: b"\xe4\xba\xac",  # 京
    20: b"\xe5\x8c",  # “北” 的前两个字节（跨 token 的不完整 UTF-8）
    21: b"\x97",  # “北” 的最后一个字节
}
_SPECIAL = {151643: "<|endoftext|>"}
_EOS = 151643


def _decode_vocab(ids: list[int]) -> str:
    """把 token ids 解码为文本（跳过特殊 token）"""
    buf = b""
    for i in ids:
        if i in _SPECIAL:
            continue
        buf += _VOCAB[i]
    return buf.decode("utf-8", errors="replace")


class _InnerTokenizer:
    """模拟 transformers 的 byte-level tokenizer"""

    def __init__(self, str_tokens: bool = False):
        # str_tokens=True 时模拟 Qwen3.5：所有 token 都以 str 形式返回
        self._str_tokens = str_tokens

    def convert_ids_to_tokens(self, ids: list[int]) -> list:
        tokens = []
        for i in ids:
            if i in _SPECIAL:
                tokens.append(_SPECIAL[i])
            elif self._str_tokens:
                tokens.append(self.decode([i]))
            else:
                tokens.append(_VOCAB[i])
        return tokens

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return _decode_vocab(ids)


class _PlainTokenizer:
    """没有 convert_ids_to_tokens 的普通 tokenizer"""

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return _decode_vocab(ids)


class _TokenizerWrapper:
    """InferenceService 使用的 TokenizerWrapper 桩件"""

    def __init__(self, inner) -> None:
        self.tokenizer = inner

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [10, 11, 12]

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        return self.tokenizer.decode(token_ids, skip_special_tokens)


class _FakeAsyncEngine:
    """按固定顺序回放 token 的 AsyncEngine 桩件

    与真实 AsyncEngine 的契约一致：先逐个发出各步生成的 token
    （包括最终被判定为停止序列、不进入文本的那几个），最后发 StreamEnd——
    num_generated_tokens 含停止序列（计入统计），
    num_output_tokens 不含（进入文本）。
    """

    def __init__(
        self, tokens: list[int], finish_reason: str = "eos", stop_token_count: int = 0
    ) -> None:
        self._tokens = tokens
        self._finish_reason = finish_reason
        self._stop_token_count = stop_token_count

    def submit_stream_request(self, request):
        for token_id in self._tokens:
            yield token_id, 0.0
        yield StreamEnd(
            finish_reason=self._finish_reason,
            num_generated_tokens=len(self._tokens),
            num_output_tokens=len(self._tokens) - self._stop_token_count,
        )


def _make_service(
    tokens: list[int],
    inner,
    finish_reason: str = "eos",
    stop_token_count: int = 0,
) -> InferenceService:
    service = object.__new__(InferenceService)
    service.tokenizer = _TokenizerWrapper(inner)
    service.async_engine = _FakeAsyncEngine(tokens, finish_reason, stop_token_count)
    service._total_requests = 0
    service._total_tokens_generated = 0
    service._total_time = 0.0
    return service


def _stream_chunks(
    service: InferenceService, stop_sequences: list[list[int]] | None = None
) -> list[dict]:
    return list(
        service.generate_stream(prompt="中国的首都是", max_tokens=16, stop_sequences=stop_sequences)
    )


def _stream_text(service: InferenceService, stop_sequences: list[list[int]] | None = None) -> str:
    """收集流式输出的文本（跳过结束 chunk）"""
    return "".join(
        c["token_text"]
        for c in _stream_chunks(service, stop_sequences)
        if c["finish_reason"] is None
    )


def _final_chunk(service: InferenceService, stop_sequences: list[list[int]] | None = None) -> dict:
    """取出携带完成信息的最后一个 chunk"""
    return _stream_chunks(service, stop_sequences)[-1]


def test_stream_does_not_duplicate_text_on_eos():
    """最后一步是特殊 token（EOS）时不得重复输出整段文本"""
    tokens = [10, 11, 12, 13, 14, _EOS]
    service = _make_service(tokens, _InnerTokenizer())

    text = _stream_text(service)

    assert text == "中国，北京"
    assert text == service.tokenizer.decode(tokens)


def test_stream_handles_multibyte_char_split_across_tokens():
    """跨 token 的不完整 UTF-8 序列由增量解码器缓冲，结果与累积解码一致"""
    tokens = [20, 21, 14, _EOS]
    service = _make_service(tokens, _InnerTokenizer())

    text = _stream_text(service)

    assert text == "北京"
    assert text == service.tokenizer.decode(tokens)


def test_stream_with_str_tokenizer_matches_full_decode():
    """tokenizer 返回 str 形式（如 Qwen3.5）时走累积解码，结果不应重复"""
    tokens = [10, 11, 12, 13, 14, _EOS]
    service = _make_service(tokens, _InnerTokenizer(str_tokens=True))

    text = _stream_text(service)

    assert text == "中国，北京"


def test_stream_without_byte_tokens_matches_full_decode():
    """tokenizer 没有 convert_ids_to_tokens 时走累积解码路径"""
    tokens = [10, 11, 12, 13, 14, _EOS]
    service = _make_service(tokens, _PlainTokenizer())

    text = _stream_text(service)

    assert text == "中国，北京"


def test_stream_reports_real_finish_reason():
    """流式结束 chunk 必须携带调度器判定的真实完成原因"""
    for reason in ["eos", "stop_token", "max_tokens", "length"]:
        service = _make_service([10, 11], _InnerTokenizer(), finish_reason=reason)

        final = _final_chunk(service)

        assert final["finish_reason"] == reason
        assert final["token_text"] == ""
        assert final["stats"]["num_generated_tokens"] == 2


def test_stream_token_chunks_have_no_finish_reason():
    """生成中的 token chunk 不应带上 finish_reason"""
    service = _make_service([10, 11, 12], _InnerTokenizer())

    chunks = _stream_chunks(service)

    assert [c["finish_reason"] for c in chunks] == [None, None, None, "eos"]


def test_stream_strips_matched_stop_sequence():
    """命中的停止序列必须从流式输出里剥离，且不能提前泄漏"""
    # 停止序列 "北京" -> [13, 14]
    tokens = [10, 11, 12, 13, 14]
    service = _make_service(
        tokens,
        _InnerTokenizer(),
        finish_reason="stop_token",
        stop_token_count=2,  # 最后两个是被剥离的停止序列
    )

    text = _stream_text(service, stop_sequences=[[13, 14]])

    assert text == "中国，"
    assert "北京" not in text
    assert text == service.tokenizer.decode(tokens[:-2])


def test_stream_stop_sequence_is_held_back_not_leaked_early():
    """停止序列的前缀不能先发出去——发出去就收不回来了"""
    tokens = [10, 13, 14]
    service = _make_service(
        tokens,
        _InnerTokenizer(),
        finish_reason="stop_token",
        stop_token_count=2,
    )

    chunks = [
        c for c in _stream_chunks(service, stop_sequences=[[13, 14]]) if c["finish_reason"] is None
    ]

    # 只有 "中" 被输出，"北"（前缀）从未出现在任何 chunk 里
    assert [c["token_text"] for c in chunks] == ["中"]


def test_stream_held_back_tokens_are_released_when_no_stop_matches():
    """扣留的 token 在确认不是停止序列后仍要照常输出，不能丢"""
    # [13, 12]：13 是停止序列 [13, 14] 的前缀，但随后转向 12，未命中
    tokens = [10, 11, 13, 12]
    service = _make_service(tokens, _InnerTokenizer(), finish_reason="eos")

    text = _stream_text(service, stop_sequences=[[13, 14]])

    assert text == "中国北，"
    assert text == service.tokenizer.decode(tokens)


def test_stream_without_stop_sequences_emits_everything():
    """不传 stop 时不应有任何扣留，行为与之前一致"""
    tokens = [10, 11, 12, 13, 14]
    service = _make_service(tokens, _InnerTokenizer(), finish_reason="eos")

    chunks = _stream_chunks(service, stop_sequences=None)

    assert [c["token_text"] for c in chunks if c["finish_reason"] is None] == [
        "中",
        "国",
        "，",
        "北",
        "京",
    ]


def test_stream_stop_stats_include_stop_sequence():
    """统计的生成 token 数应包含停止序列（它们确实被模型生成了）"""
    service = _make_service(
        [10, 11, 12, 13, 14],
        _InnerTokenizer(),
        finish_reason="stop_token",
        stop_token_count=2,
    )

    final = _final_chunk(service, stop_sequences=[[13, 14]])

    assert final["finish_reason"] == "stop_token"
    # 5 个 token 全部生成，其中后 2 个是停止序列：计入统计，但不进入文本
    assert final["stats"]["num_generated_tokens"] == 5
    assert final["stats"]["tokens_per_second"] > 0


def test_async_engine_end_marker_carries_finish_reason():
    """AsyncEngine 结束流式请求时，结束标记里要带上序列的真实完成原因"""

    async_engine = object.__new__(AsyncEngine)
    async_engine._pending_requests = {}

    result_queue: Queue = Queue()
    seq = Sequence(
        request=GenerationRequest(
            prompt="hi", prompt_token_ids=torch.tensor([1, 2]), max_tokens=4, request_id="req-1"
        ),
        generated_token_ids=[10, 11, 12],
        finish_reason="stop_token",
        stop_token_len=1,
    )
    async_engine._pending_requests["req-1"] = PendingRequest(
        request=GenerationRequest(
            prompt="hi",
            prompt_token_ids=torch.tensor([1, 2]),
            max_tokens=4,
            request_id="req-1",
        ),
        result_queue=result_queue,
        is_stream=True,
    )

    async_engine._handle_finished_sequence(seq)

    marker = result_queue.get_nowait()
    assert isinstance(marker, StreamEnd)
    assert marker.finish_reason == "stop_token"
    # 生成数含停止序列，输出数不含——两者都要传给流式调用方
    assert marker.num_generated_tokens == 3
    assert marker.num_output_tokens == 2
    assert "req-1" not in async_engine._pending_requests
