"""模型配置：通用 `ModelConfig` 与 Qwen3.5 的 `Qwen3_5Config`。"""

import json
from dataclasses import dataclass, field
from pathlib import Path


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

    # 其他配置
    rms_norm_eps: float = 1e-6  # RMSNorm的epsilon
    tie_word_embeddings: bool = False  # 是否共享embedding和lm_head
    no_bias: bool = False  # 是否不使用bias

    @classmethod
    def from_pretrained(cls, model_path: str) -> "ModelConfig":
        """从config.json加载配置"""
        # 读取config.json
        config_file = Path(model_path) / "config.json"
        with config_file.open() as f:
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
                "num_key_value_heads", config_dict["num_attention_heads"]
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


@dataclass
class Qwen3_5Config:
    """Qwen3.5 模型配置类（仅文本模型）"""

    # 基础信息
    model_path: str = ""
    model_type: str = "qwen3_5"

    # 模型结构参数
    vocab_size: int = 248320
    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_hidden_layers: int = 32
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 256
    hidden_act: str = "silu"
    max_position_embeddings: int = 32768

    # RoPE 配置
    rope_theta: float = 10000.0
    partial_rotary_factor: float = 0.25

    # Normalization
    rms_norm_eps: float = 1e-6

    # Linear Attention 参数（GatedDeltaNet）
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32

    # Layer 类型配置（混合架构）
    layer_types: list[str] = field(default_factory=list)

    # 其他配置
    attention_bias: bool = False
    attention_dropout: float = 0.0
    initializer_range: float = 0.02
    use_cache: bool = True
    tie_word_embeddings: bool = False

    # Token IDs
    pad_token_id: int | None = None
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = None

    # 数据类型
    torch_dtype: str = "float16"

    def __post_init__(self):
        """初始化后处理，生成 layer_types"""
        if not self.layer_types:
            # 默认每4层中3层使用 linear attention，1层使用 full attention
            # Pattern: linear, linear, linear, full, linear, linear, linear, full, ...
            full_attention_interval = 4
            self.layer_types = [
                "linear_attention" if bool((i + 1) % full_attention_interval) else "full_attention"
                for i in range(self.num_hidden_layers)
            ]

    @classmethod
    def from_pretrained(cls, model_path: str) -> "Qwen3_5Config":
        """从 HuggingFace config.json 加载配置"""
        import json
        from pathlib import Path

        config_file = Path(model_path) / "config.json"
        with config_file.open() as f:
            config_dict = json.load(f)

        # 处理 text_config（如果是多模态模型）
        if "text_config" in config_dict:
            config_dict = config_dict["text_config"]

        # 处理 rope_parameters
        rope_theta = 10000.0
        partial_rotary_factor = 0.25
        if "rope_parameters" in config_dict and config_dict["rope_parameters"]:
            rope_params = config_dict["rope_parameters"]
            rope_theta = rope_params.get("rope_theta", rope_theta)
            partial_rotary_factor = rope_params.get("partial_rotary_factor", partial_rotary_factor)
        else:
            rope_theta = config_dict.get("rope_theta", rope_theta)

        return cls(
            model_path=model_path,
            model_type=config_dict.get("model_type", "qwen3_5"),
            vocab_size=config_dict.get("vocab_size", 248320),
            hidden_size=config_dict.get("hidden_size", 4096),
            intermediate_size=config_dict.get("intermediate_size", 12288),
            num_hidden_layers=config_dict.get("num_hidden_layers", 32),
            num_attention_heads=config_dict.get("num_attention_heads", 16),
            num_key_value_heads=config_dict.get("num_key_value_heads", 4),
            head_dim=config_dict.get("head_dim", 256),
            hidden_act=config_dict.get("hidden_act", "silu"),
            max_position_embeddings=config_dict.get("max_position_embeddings", 32768),
            rope_theta=rope_theta,
            partial_rotary_factor=partial_rotary_factor,
            rms_norm_eps=config_dict.get("rms_norm_eps", 1e-6),
            linear_conv_kernel_dim=config_dict.get("linear_conv_kernel_dim", 4),
            linear_key_head_dim=config_dict.get("linear_key_head_dim", 128),
            linear_value_head_dim=config_dict.get("linear_value_head_dim", 128),
            linear_num_key_heads=config_dict.get("linear_num_key_heads", 16),
            linear_num_value_heads=config_dict.get("linear_num_value_heads", 32),
            layer_types=config_dict.get("layer_types", []),
            attention_bias=config_dict.get("attention_bias", False),
            attention_dropout=config_dict.get("attention_dropout", 0.0),
            initializer_range=config_dict.get("initializer_range", 0.02),
            use_cache=config_dict.get("use_cache", True),
            tie_word_embeddings=config_dict.get("tie_word_embeddings", False),
            pad_token_id=config_dict.get("pad_token_id"),
            bos_token_id=config_dict.get("bos_token_id"),
            eos_token_id=config_dict.get("eos_token_id"),
            torch_dtype=config_dict.get("torch_dtype", "float16"),
        )
