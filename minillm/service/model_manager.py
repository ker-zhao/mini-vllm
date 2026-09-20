"""Model manager for loading and managing inference models."""

import logging
from pathlib import Path

import torch

from minillm import load_model
from minillm.distributed.switch import use_tp
from minillm.models.base_model import BaseModel
from minillm.tokenizer import TokenizerWrapper

logger = logging.getLogger(__name__)


class ModelManager:
    """
    模型管理器

    负责模型的加载、缓存和生命周期管理
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        trust_remote_code: bool = True,
        tp_rank: int = 0,
        tp_size: int = 1,
    ):
        """
        初始化模型管理器

        Args:
            model_path: 模型路径 (本地路径或 HuggingFace model ID)
            device: 设备 (cuda/cpu)
            trust_remote_code: 是否信任远程代码
            tp_rank: 张量并行 rank（由 torchrun 提供）
            tp_size: 张量并行度
        """
        self.model_path = (
            Path(model_path) if "/" not in model_path or Path(model_path).exists() else model_path
        )
        self.device = device
        self.trust_remote_code = trust_remote_code
        self.tp_rank = tp_rank
        self.tp_size = tp_size

        self._model: BaseModel | None = None
        self._tokenizer: TokenizerWrapper | None = None
        self._model_name: str | None = None

        logger.info(f"ModelManager initialized with path: {self.model_path}, device: {self.device}")

    def load(self) -> tuple[BaseModel, TokenizerWrapper]:
        """
        加载模型和 tokenizer

        Returns:
            (model, tokenizer) 元组

        Raises:
            RuntimeError: 模型加载失败
        """
        if self._model is not None and self._tokenizer is not None:
            logger.info("Model already loaded, returning cached instance")
            return self._model, self._tokenizer

        try:
            logger.info(f"Loading model from {self.model_path}...")

            # 加载模型（tp_rank/tp_size 会传给加载器做一致性校验；
            # 权重实际怎么切分由 minillm.distributed 的全局上下文决定）
            self._model = load_model(
                str(self.model_path),
                device=self.device,
                tp_rank=self.tp_rank,
                tp_size=self.tp_size,
            )
            self._model.eval()  # 设置为评估模式

            # 加载 tokenizer
            logger.info("Loading tokenizer...")
            self._tokenizer = TokenizerWrapper(str(self.model_path))

            # 提取模型名称
            if isinstance(self.model_path, Path):
                self._model_name = self.model_path.name
            else:
                self._model_name = self.model_path.split("/")[-1]

            # 打印模型信息
            num_params = sum(p.numel() for p in self._model.parameters())
            logger.info(f"✓ Model loaded successfully: {self._model_name}")
            logger.info(f"  Parameters: {num_params / 1e9:.2f}B")
            logger.info(f"  Device: {self.device}")
            logger.info(f"  EOS token ID: {self._tokenizer.eos_token_id}")

            return self._model, self._tokenizer

        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise RuntimeError(f"Model loading failed: {e}") from e

    @property
    def model(self) -> BaseModel:
        """获取模型实例"""
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load() first.")
        return self._model

    @property
    def tokenizer(self) -> TokenizerWrapper:
        """获取 tokenizer 实例"""
        if self._tokenizer is None:
            raise RuntimeError("Tokenizer not loaded. Call load() first.")
        return self._tokenizer

    @property
    def model_name(self) -> str:
        """获取模型名称"""
        if self._model_name is None:
            raise RuntimeError("Model not loaded. Call load() first.")
        return self._model_name

    @property
    def is_loaded(self) -> bool:
        """检查模型是否已加载"""
        return self._model is not None and self._tokenizer is not None

    def get_model_info(self) -> dict:
        """
        获取模型信息

        Returns:
            包含模型信息的字典
        """
        if self._model is None or self._tokenizer is None:
            return {
                "loaded": False,
                "model_path": str(self.model_path),
                "device": self.device,
            }

        num_params = sum(p.numel() for p in self._model.parameters())

        return {
            "loaded": True,
            "model_name": self._model_name,
            "model_path": str(self.model_path),
            "device": self.device,
            "num_parameters": num_params,
            "num_parameters_str": f"{num_params / 1e9:.2f}B",
            "eos_token_id": self._tokenizer.eos_token_id,
        }

    def health_check(self) -> dict:
        """
        健康检查

        张量并行下**不做**真实前向：健康检查运行在 HTTP 线程上，而模型前向
        必须由 AsyncEngine 的唯一 worker 线程驱动——各 rank 靠该线程的固定同步点
        保持 lockstep。在 HTTP 线程里跑前向会发起没人匹配的集合通信，让所有
        rank 一起挂死到超时（实测症状是 /health 卡满 180s 后 gloo pair 被关闭）。

        Returns:
            健康状态字典
        """
        if self._model is None or self._tokenizer is None:
            return {
                "status": "unhealthy",
                "reason": "Model not loaded",
            }

        if use_tp():
            return {
                "status": "healthy",
                "model_name": self._model_name,
                "device": self.device,
                "forward_check": "skipped (tensor parallel)",
            }

        try:
            # 简单的前向传播测试
            test_input = torch.tensor([[1, 2, 3]], device=self.device)
            with torch.no_grad():
                _ = self._model(test_input)

            return {
                "status": "healthy",
                "model_name": self._model_name,
                "device": self.device,
            }
        except Exception as e:
            return {
                "status": "unhealthy",
                "reason": f"Model forward pass failed: {e}",
            }

    def unload(self) -> None:
        """卸载模型释放内存"""
        if self._model is not None:
            logger.info("Unloading model...")
            del self._model
            self._model = None

        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None

        # 清理 CUDA 缓存
        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.info("CUDA cache cleared")

        logger.info("Model unloaded")

    def __repr__(self) -> str:
        return (
            f"ModelManager(model_path={self.model_path}, "
            f"device={self.device}, loaded={self.is_loaded})"
        )
