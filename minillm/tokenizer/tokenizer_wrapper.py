"""Tokenizer wrapper for HuggingFace tokenizers."""

from transformers import AutoTokenizer


class TokenizerWrapper:
    """Tokenizer 包装器"""

    def __init__(self, model_path: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

        # 获取特殊 tokens
        self.bos_token_id = self.tokenizer.bos_token_id
        self.eos_token_id = self.tokenizer.eos_token_id
        self.pad_token_id = self.tokenizer.pad_token_id

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        """将文本编码为 token IDs"""
        return self.tokenizer.encode(text, add_special_tokens=add_special_tokens)

    def decode(self, token_ids: list[int] | int, skip_special_tokens: bool = True) -> str:
        """将 token IDs 解码为文本"""
        result = self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)
        return str(result)

    def batch_encode(self, texts: list[str], add_special_tokens: bool = True) -> list[list[int]]:
        """批量编码"""
        return [self.encode(text, add_special_tokens) for text in texts]

    def batch_decode(
        self, batch_token_ids: list[list[int]], skip_special_tokens: bool = True
    ) -> list[str]:
        """批量解码"""
        return [self.decode(token_ids, skip_special_tokens) for token_ids in batch_token_ids]
