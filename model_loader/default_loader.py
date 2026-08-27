import torch.nn as nn
from typing import Set

from .base_loader import BaseModelLoader
from .weight_utils import (
    find_weight_files,
    safetensors_weights_iterator,
    pytorch_weights_iterator
)
from .exceptions import WeightLoadingError
from ..config.model_config import ModelConfig
from ..utils.logger import init_logger

logger = init_logger(__name__)

class DefaultModelLoader(BaseModelLoader):
    """默认模型加载器：支持SafeTensors和PyTorch格式"""

    def load_weights(
        self,
        model: nn.Module,
        model_config: ModelConfig
    ) -> None:
        """加载权重"""
        # 1. 查找权重文件
        weight_files, format_type = find_weight_files(model_config.model_path)
        logger.info(
            f"Found {len(weight_files)} weight file(s) "
            f"(format: {format_type})"
        )

        # 2. 获取权重迭代器
        if format_type == "safetensors":
            weights_iter = safetensors_weights_iterator(weight_files)
        else:
            weights_iter = pytorch_weights_iterator(weight_files)

        # 3. 收集HF提供的所有权重名称，并传递给模型加载
        hf_provided_weights = set()
        def tracking_iterator(iterator):
            """包装迭代器，追踪HF提供的权重名称"""
            for hf_name, tensor in iterator:
                hf_provided_weights.add(hf_name)
                yield (hf_name, tensor)

        # 4. 调用模型的load_weights方法（使用追踪迭代器）
        loaded_params = model.load_weights(tracking_iterator(weights_iter))

        # 5. 验证权重完整性
        self._validate_weights(model, loaded_params, hf_provided_weights)

        logger.info(f"Successfully loaded {len(loaded_params)} parameters")

    def _validate_weights(
        self,
        model: nn.Module,
        loaded_params: Set[str],
        hf_provided_weights: Set[str]
    ) -> None:
        """
        验证权重加载的完整性

        Args:
            model: 模型实例
            loaded_params: 我们模型中已加载的参数名（我们的命名）
            hf_provided_weights: HF提供的权重名（HF的命名）
        """
        # 获取模型期望的参数
        expected_params = {name for name, _ in model.named_parameters()}

        # 检查1: 模型中有哪些参数没被加载（我们定义了但HF没提供对应的）
        missing_params = expected_params - loaded_params

        # 过滤掉可以接受缺失的参数（例如LayerNorm的bias在某些模型中不存在）
        acceptable_missing = set()
        for param in missing_params:
            # LayerNorm的bias在某些模型（如Qwen）中不存在
            if param.endswith('.bias') and ('ln_' in param or 'ln_f' in param or 'layernorm' in param.lower() or 'norm' in param):
                acceptable_missing.add(param)
                logger.debug(f"Acceptable missing bias: {param}")

        if acceptable_missing:
            logger.warning(
                f"Model parameters are missing from HF weights: {acceptable_missing}"
            )
        # 真正缺失的参数（严重问题）
        critical_missing = missing_params - acceptable_missing

        if critical_missing:
            raise WeightLoadingError(
                f"Model parameters not loaded from HF weights: {critical_missing}"
            )

        # 检查2: HF提供了哪些权重我们没用上（这是关键检查！）
        # 需要通过模型的映射函数来判断
        unused_hf_weights = set()

        for hf_name in hf_provided_weights:
            # 尝试通过模型的映射函数获取对应的参数名
            try:
                our_name = model._map_weight_name(hf_name)

                # 如果映射返回None，说明这个权重被模型主动跳过（比如不需要的权重）
                if our_name is None:
                    # 报错
                    logger.error(
                        f"HF weight {hf_name} is not used by the model. "
                        f"This might indicate a mapping issue or missing parameters in model definition."
                    )

                # 如果映射后的名称不在已加载列表中，说明有问题
                if our_name not in loaded_params:
                    unused_hf_weights.add(hf_name)

            except Exception as e:
                # 如果模型没有_map_weight_name方法，跳过这个检查
                logger.debug(f"Cannot check mapping for {hf_name}: {e}")
                break

        # 报告未使用的HF权重（警告级别，因为可能是有意跳过的）
        if unused_hf_weights:
            logger.warning(
                f"HF provided {len(unused_hf_weights)} weights that were not used by the model. "
                f"This might indicate a mapping issue or missing parameters in model definition."
            )
            # 显示前5个未使用的权重作为示例
            sample = list(unused_hf_weights)[:5]
            for weight in sample:
                logger.warning(f"  - Unused HF weight: {weight}")

            if len(unused_hf_weights) > 5:
                logger.warning(f"  - ... and {len(unused_hf_weights) - 5} more")
            logger.error("Loading incomplete. Please check the logs for details.")

        # 总结
        logger.info(f"Validation summary:")
        logger.info(f"  - HF provided: {len(hf_provided_weights)} weights")
        logger.info(f"  - Model loaded: {len(loaded_params)} parameters")
        logger.info(f"  - Acceptable missing: {len(acceptable_missing)} (e.g., LayerNorm bias)")
        if unused_hf_weights:
            logger.info(f"  - Unused HF weights: {len(unused_hf_weights)} ⚠️")
