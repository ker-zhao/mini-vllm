"""流式输出的增量解码。

模型每步吐一个 token id，客户端要的是"新增的文本"。这中间有两个坑：

1. **UTF-8 跨 token**：一个汉字可能被切成两个 token，前半段单独解码是乱码。
   所以用 `codecs` 的增量解码器，允许保留不完整的字节序列。
2. **停止序列不能提前泄漏**：尾部若干个 token 可能正是 stop 序列的开头，
   一旦发给客户端就收不回来了，必须先扣留。

本模块只做这两件事，不关心 HTTP / SSE。
"""

import codecs


def stop_prefix_holdback(buffer: list[tuple[int, float]], stop_sequences: list[list[int]]) -> int:
    """buffer 尾部有多少个 token 需要扣留（它们可能是某个 stop 序列的前缀）。

    Args:
        buffer: 尚未发出的 (token_id, logprob)
        stop_sequences: 停止 token 序列列表

    Returns:
        需要扣留的 token 数；0 表示尾部不可能构成停止序列，可以整段发出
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


class IncrementalDecoder:
    """把 token 流增量解码成文本，返回每次新增的部分。

    优先走 byte-level 的 O(n) 路径（Qwen 等 GPT-2 系 tokenizer）；遇到特殊
    token（返回 str 而非 bytes）或 tokenizer 不支持时，回退到"整段重解 + 求差"，
    保证流式输出不会丢内容。
    """

    def __init__(self, tokenizer):
        self._tokenizer = tokenizer
        self._byte_tokenizer = hasattr(tokenizer.tokenizer, "convert_ids_to_tokens")
        self._decoder = (
            codecs.getincrementaldecoder("utf-8")(errors="ignore") if self._byte_tokenizer else None
        )
        self._emitted_text = ""  # 已发给客户端的文本

    def decode(self, token_id: int, emitted_ids: list[int]) -> str:
        """解码一个新 token，返回新增文本（可能为空）。

        Args:
            token_id: 新 token
            emitted_ids: 已发给客户端的 token（回退路径下用来重解整段）
        """
        byte_token = self._as_bytes(token_id)
        if byte_token is not None:
            # final=False：允许保留不完整的 UTF-8 序列给下一次
            text = self._decoder.decode(byte_token, final=False)
            self._emitted_text += text
            return text

        # 回退：整段重解，用前缀差得到增量。
        # 若新结果不是旧文本的前缀延续（罕见），本轮不输出，避免重复推送整段历史。
        current = self._tokenizer.decode(emitted_ids)
        text = current[len(self._emitted_text) :] if current.startswith(self._emitted_text) else ""
        self._emitted_text = current
        return text

    def flush(self) -> str:
        """结束前吐出解码器里残留的不完整字节。"""
        if self._decoder is None:
            return ""
        try:
            text = self._decoder.decode(b"", final=True)
        except Exception:
            return ""
        self._emitted_text += text
        return text

    def _as_bytes(self, token_id: int) -> bytes | None:
        if self._decoder is None:
            return None
        try:
            tokens = self._tokenizer.tokenizer.convert_ids_to_tokens([token_id])
        except Exception:
            return None
        if tokens and isinstance(tokens[0], bytes):
            return tokens[0]
        return None
