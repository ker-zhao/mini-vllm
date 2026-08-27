from dataclasses import dataclass
from typing import Optional

@dataclass
class ModelConfig:
    """模型配置类"""

    # 基础信息
    model_path: str                    # 模型路径或HF ID
    architecture: str                  # 架构名称
    model_type: str                    # 模型类型（llama, gpt2等）

    # 模型结构参数
    hidden_size: int                   # 隐藏层维度
    num_hidden_layers: int             # 层数
    num_attention_heads: int           # 注意力头数
    num_key_value_heads: Optional[int] # KV头数（GQA）
    intermediate_size: int             # FFN中间维度
    vocab_size: int                    # 词表大小
    max_position_embeddings: int       # 最大序列长度

    # 数据类型
    torch_dtype: str = "float16"       # 权重数据类型

    # RoPE配置
    rope_theta: float = 10000.0        # RoPE基础频率

    # 其他配置
    rms_norm_eps: float = 1e-6         # RMSNorm的epsilon
    tie_word_embeddings: bool = False  # 是否共享embedding和lm_head
    no_bias: bool = False              # 是否不使用bias

    @classmethod
    def from_pretrained(cls, model_path: str) -> "ModelConfig":
        """从config.json加载配置"""
        import json
        import os

        # 读取config.json
        config_file = os.path.join(model_path, "config.json")
        with open(config_file, 'r') as f:
            config_dict = json.load(f)

        # 映射HF字段到我们的字段
        return cls(
            model_path=model_path,
            architecture=config_dict["architectures"][0],
            model_type=config_dict.get("model_type", "llama"),
            hidden_size=config_dict["hidden_size"],
            num_hidden_layers=config_dict["num_hidden_layers"],
            num_attention_heads=config_dict["num_attention_heads"],
            num_key_value_heads=config_dict.get(
                "num_key_value_heads",
                config_dict["num_attention_heads"]
            ),
            intermediate_size=config_dict["intermediate_size"],
            vocab_size=config_dict["vocab_size"],
            max_position_embeddings=config_dict["max_position_embeddings"],
            torch_dtype=config_dict.get("torch_dtype", "float16"),
            rope_theta=config_dict.get("rope_theta", 10000.0),
            rms_norm_eps=config_dict.get("rms_norm_eps", 1e-6),
            tie_word_embeddings=config_dict.get("tie_word_embeddings", False),
            no_bias=config_dict.get("no_bias", False),
        )
