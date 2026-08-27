from abc import ABC, abstractmethod
import torch
import torch.nn as nn
from typing import Set, Generator, Tuple

class BaseModel(nn.Module, ABC):
    """模型基类"""

    @abstractmethod
    def load_weights(
        self,
        weights_iterator: Generator[Tuple[str, torch.Tensor], None, None]
    ) -> Set[str]:
        """
        加载权重（子类必须实现）

        Args:
            weights_iterator: 权重迭代器，yield (name, tensor)

        Returns:
            已加载的参数名称集合
        """
        raise NotImplementedError

    @abstractmethod
    def forward(self, input_ids: torch.Tensor, **kwargs) -> torch.Tensor:
        """前向传播（子类必须实现）"""
        raise NotImplementedError
