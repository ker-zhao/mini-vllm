from abc import ABC, abstractmethod
import torch
import torch.nn as nn
from typing import Optional

from ..config.model_config import ModelConfig
from ..models import get_model_class
from ..utils.logger import init_logger
from ..utils.path_utils import resolve_model_path, validate_model_directory
from .exceptions import ModelNotFoundError, ConfigurationError

logger = init_logger(__name__)

class BaseModelLoader(ABC):
    """模型加载器基类"""

    def __init__(self, **kwargs):
        """
        初始化加载器

        Args:
            **kwargs: 额外配置（为分布式预留）
                - tp_rank: Tensor Parallelism rank (Week 13)
                - tp_size: Tensor Parallelism size (Week 13)
        """
        self.tp_rank = kwargs.get("tp_rank", 0)
        self.tp_size = kwargs.get("tp_size", 1)

        if self.tp_size > 1:
            logger.warning(
                "Tensor Parallelism is not implemented in Week 9. "
                "tp_size will be ignored."
            )

    def load_model(
        self,
        model_path: str,
        device: str = "cuda",
        dtype: Optional[torch.dtype] = None
    ) -> nn.Module:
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

        # 3. 加载配置
        model_config = ModelConfig.from_pretrained(model_path)
        logger.info(
            f"Loaded config: {model_config.architecture} "
            f"({model_config.num_hidden_layers} layers)"
        )

        # 4. 初始化模型结构（CPU上，权重随机）
        model = self._initialize_model(model_config, dtype)
        logger.info("Initialized model structure")

        # 5. 加载权重（子类实现）
        self.load_weights(model, model_config)
        logger.info("Loaded weights")

        # 6. 移动到目标设备
        model = model.to(device)
        logger.info(f"Moved model to {device}")

        # 7. 设置为评估模式
        model.eval()

        logger.info("Model loading complete")
        return model

    def _initialize_model(
        self,
        model_config: ModelConfig,
        dtype: Optional[torch.dtype] = None
    ) -> nn.Module:
        """初始化模型结构"""
        # 获取模型类
        model_class = get_model_class(model_config.architecture)

        # 设置数据类型
        if dtype is None:
            dtype_str = model_config.torch_dtype
            dtype = getattr(torch, dtype_str, torch.float16)

        # 实例化模型
        with torch.device("cpu"):
            model = model_class(model_config)

        return model

    @abstractmethod
    def load_weights(
        self,
        model: nn.Module,
        model_config: ModelConfig
    ) -> None:
        """
        加载权重到模型（子类实现）

        Args:
            model: 已初始化的模型（权重随机）
            model_config: 模型配置
        """
        raise NotImplementedError
