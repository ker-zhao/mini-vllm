from dataclasses import dataclass


@dataclass
class ModelConfig:
    """模型配置类"""

    # 基础信息
    model_path: str  # 模型路径或HF ID
    architecture: str  # 架构名称
    model_type: str  # 模型类型（llama, gpt2等）

    # 模型结构参数
    hidden_size: int  # 隐藏层维度
    num_hidden_layers: int  # 层数
    num_attention_heads: int  # 注意力头数
    num_key_value_heads: int | None  # KV头数（GQA）
    intermediate_size: int  # FFN中间维度
    vocab_size: int  # 词表大小
    max_position_embeddings: int  # 最大序列长度

    # 数据类型
    torch_dtype: str = "float16"  # 权重数据类型

    # RoPE配置
    rope_theta: float = 10000.0  # RoPE基础频率
    rope_parameters: dict | None = None  # RoPE扩展参数（Qwen3.5的MRoPE）

    # 其他配置
    rms_norm_eps: float = 1e-6  # RMSNorm的epsilon
    tie_word_embeddings: bool = False  # 是否共享embedding和lm_head
    no_bias: bool = False  # 是否不使用bias

    # Qwen3.5 LinearAttention 参数
    head_dim: int | None = None  # 特殊head_dim（不是hidden_size // num_attention_heads）
    linear_key_head_dim: int | None = None  # LinearAttention的key head维度
    linear_value_head_dim: int | None = None  # LinearAttention的value head维度
    linear_num_key_heads: int | None = None  # LinearAttention的key头数
    linear_num_value_heads: int | None = None  # LinearAttention的value头数
    linear_conv_kernel_dim: int | None = None  # LinearAttention的Conv1d kernel size
    layer_types: list[str] | None = None  # 每层的类型（linear_attention或full_attention）

    @classmethod
    def from_pretrained(cls, model_path: str) -> "ModelConfig":
        """从config.json加载配置"""
        import json
        from pathlib import Path

        # 读取config.json
        config_file = Path(model_path) / "config.json"
        with config_file.open() as f:
            config_dict = json.load(f)

        # 处理多模态模型（Qwen3.5）的text_config
        if "text_config" in config_dict:
            text_config = config_dict["text_config"]
            # 保留顶层的架构信息
            architecture = config_dict["architectures"][0]
            model_type = config_dict.get("model_type", "qwen3_5")
            tie_word_embeddings = config_dict.get("tie_word_embeddings", False)
        else:
            text_config = config_dict
            architecture = config_dict["architectures"][0]
            model_type = config_dict.get("model_type", "llama")
            tie_word_embeddings = config_dict.get("tie_word_embeddings", False)

        # 处理RoPE参数
        rope_theta = text_config.get("rope_theta", 10000.0)
        rope_parameters = text_config.get("rope_parameters")
        if rope_parameters:
            rope_theta = rope_parameters.get("rope_theta", rope_theta)

        # 映射HF字段到我们的字段
        return cls(
            model_path=model_path,
            architecture=architecture,
            model_type=model_type,
            hidden_size=text_config["hidden_size"],
            num_hidden_layers=text_config["num_hidden_layers"],
            num_attention_heads=text_config["num_attention_heads"],
            num_key_value_heads=text_config.get(
                "num_key_value_heads", text_config["num_attention_heads"]
            ),
            intermediate_size=text_config["intermediate_size"],
            vocab_size=text_config["vocab_size"],
            max_position_embeddings=text_config["max_position_embeddings"],
            torch_dtype=text_config.get("torch_dtype", "float16"),
            rope_theta=rope_theta,
            rope_parameters=rope_parameters,
            rms_norm_eps=text_config.get("rms_norm_eps", 1e-6),
            tie_word_embeddings=tie_word_embeddings,
            no_bias=text_config.get("no_bias", False),
            # Qwen3.5 LinearAttention 参数
            head_dim=text_config.get("head_dim"),
            linear_key_head_dim=text_config.get("linear_key_head_dim"),
            linear_value_head_dim=text_config.get("linear_value_head_dim"),
            linear_num_key_heads=text_config.get("linear_num_key_heads"),
            linear_num_value_heads=text_config.get("linear_num_value_heads"),
            linear_conv_kernel_dim=text_config.get("linear_conv_kernel_dim"),
            layer_types=text_config.get("layer_types"),
        )
