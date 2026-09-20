from abc import ABC, abstractmethod

import torch

from ..config.model_config import ModelConfig
from ..distributed.switch import get_tp_context, use_tp
from ..models import get_config_class, get_model_class
from ..models.base_model import BaseModel
from ..utils.dtype_utils import resolve_dtype
from ..utils.logger import init_logger
from ..utils.path_utils import resolve_model_path, validate_model_directory
from .exceptions import ModelNotFoundError

logger = init_logger(__name__)


class BaseModelLoader(ABC):
    """模型加载器基类"""

    def __init__(self, **kwargs):
        """
        初始化加载器

        Args:
            **kwargs: 额外配置
                - tp_rank: Tensor Parallelism rank
                - tp_size: Tensor Parallelism size
        """
        self.tp_rank = kwargs.get("tp_rank", 0)
        self.tp_size = kwargs.get("tp_size", 1)
        self._validate_tp_config()

    def _validate_tp_config(self) -> None:
        """
        校验加载器参数与已初始化的张量并行上下文是否一致。

        权重的切分由 :mod:`minillm.distributed` 的全局上下文驱动，
        这里的一致性检查用于尽早发现"传了 tp_size 但没初始化 process group"
        这类配置错误。张量并行关闭时直接返回。
        """
        if not use_tp():
            return

        ctx = get_tp_context()
        if ctx is None:  # pragma: no cover - use_tp() 为真时 ctx 必然存在
            return

        if self.tp_size != ctx.world_size or self.tp_rank != ctx.rank:
            raise ValueError(
                f"加载器参数与张量并行上下文不一致: "
                f"tp_rank={self.tp_rank}/tp_size={self.tp_size}，"
                f"但上下文为 rank={ctx.rank}/world_size={ctx.world_size}"
            )

    def load_model(
        self, model_path: str, device: str = "cuda", dtype: torch.dtype | None = None
    ) -> BaseModel:
        """
        完整的模型加载流程

        Args:
            model_path: 模型路径或HuggingFace ID
            device: 目标设备 ("cuda", "cpu")
            dtype: 数据类型（None则使用config中的配置）

        Returns:
            加载完成的模型
        """
        logger.info(f"Loading model from: {model_path}")

        # 1. 解析路径
        model_path = resolve_model_path(model_path)
        logger.info(f"Resolved model path: {model_path}")

        # 2. 验证目录
        is_valid, error_msg = validate_model_directory(model_path)
        if not is_valid:
            raise ModelNotFoundError(error_msg)

        # 3. 加载配置 - 首先读取架构信息，然后使用对应的配置类
        import json
        from pathlib import Path
        from typing import Any

        config_file = Path(model_path) / "config.json"
        with config_file.open() as f:
            config_dict = json.load(f)

        architecture = config_dict["architectures"][0]

        # 尝试获取架构特定的配置类
        config_class: type[Any] | None = get_config_class(architecture)

        if config_class is not None:
            # 使用架构特定的配置类
            model_config = config_class.from_pretrained(model_path)
            logger.info(
                f"Loaded config using {config_class.__name__}: {architecture} "
                f"({model_config.num_hidden_layers} layers)"
            )
        else:
            # 回退到通用 ModelConfig
            model_config = ModelConfig.from_pretrained(model_path)
            logger.info(
                f"Loaded config: {model_config.architecture} ({model_config.num_hidden_layers} layers)"
            )

        # 4. 初始化模型结构（CPU上，权重随机）
        model = self._initialize_model(model_config)
        logger.info("Initialized model structure")

        # 5. 加载权重（子类实现）
        self.load_weights(model, model_config)
        logger.info("Loaded weights")

        # 6. 转换为目标 dtype 并移动到目标设备
        resolved_dtype = self._resolve_dtype(model_config, dtype)
        model = model.to(device=device, dtype=resolved_dtype)
        logger.info(f"Moved model to {device} (dtype={resolved_dtype})")

        # 7. 设置为评估模式
        model.eval()

        logger.info("Model loading complete")
        return model

    def _initialize_model(self, model_config) -> BaseModel:
        """初始化模型结构"""
        # 获取架构名称（支持不同的配置类）
        if hasattr(model_config, "architecture"):
            architecture = model_config.architecture
        else:
            # 对于没有 architecture 属性的配置，从类型推断
            # 例如 Qwen3_5Config -> Qwen3_5ForConditionalGeneration
            config_class_name = type(model_config).__name__
            if config_class_name == "Qwen3_5Config":
                architecture = "Qwen3_5ForConditionalGeneration"
            else:
                raise ValueError(
                    f"Cannot determine architecture from config type: {config_class_name}"
                )

        # 获取模型类
        model_class = get_model_class(architecture)

        # 实例化模型（始终以 fp32 初始化，权重加载完成后再整体转换）
        with torch.device("cpu"):
            return model_class(model_config)

    @staticmethod
    def _resolve_dtype(model_config, dtype: torch.dtype | None) -> torch.dtype:
        """
        解析目标 dtype：显式指定优先，否则回退到 config 的 torch_dtype

        Args:
            model_config: 模型配置
            dtype: 显式指定的 dtype；None 时回退到 config 的 torch_dtype

        Returns:
            最终使用的 dtype
        """
        return resolve_dtype(dtype, fallback_from=model_config)

    @abstractmethod
    def load_weights(self, model: BaseModel, model_config: ModelConfig) -> None:
        """
        加载权重到模型（子类实现）

        Args:
            model: 已初始化的模型（权重随机）
            model_config: 模型配置
        """
        raise NotImplementedError
