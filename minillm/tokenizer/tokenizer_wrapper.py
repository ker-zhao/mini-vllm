"""Tokenizer wrapper for HuggingFace tokenizers."""

import json
from pathlib import Path

from transformers import AutoTokenizer


class TokenizerWrapper:
    """Tokenizer 包装器"""

    def __init__(self, model_path: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

        # 获取特殊 tokens
        self.bos_token_id = self.tokenizer.bos_token_id
        self.eos_token_id = self.tokenizer.eos_token_id
        self.pad_token_id = self.tokenizer.pad_token_id

        # 如果 tokenizer 没有 eos_token_id，尝试从 generation_config.json 加载
        if self.eos_token_id is None:
            generation_config_path = Path(model_path) / "generation_config.json"
            if generation_config_path.exists():
                with generation_config_path.open() as f:
                    generation_config = json.load(f)
                    if "eos_token_id" in generation_config:
                        self.eos_token_id = generation_config["eos_token_id"]
                        # 如果是列表，取第一个
                        if isinstance(self.eos_token_id, list):
                            self.eos_token_id = self.eos_token_id[0]

        # 同样处理 pad_token_id
        if self.pad_token_id is None and self.eos_token_id is not None:
            # 很多模型使用 eos_token 作为 pad_token
            generation_config_path = Path(model_path) / "generation_config.json"
            if generation_config_path.exists():
                with generation_config_path.open() as f:
                    generation_config = json.load(f)
                    if "pad_token_id" in generation_config:
                        self.pad_token_id = generation_config["pad_token_id"]
                        if isinstance(self.pad_token_id, list):
                            self.pad_token_id = self.pad_token_id[0]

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
