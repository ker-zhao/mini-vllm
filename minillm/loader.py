"""HuggingFace 权重加载：文件发现、分片索引、SafeTensors/PyTorch 迭代器。

对外只暴露 :func:`load_model`。加载流程是固定的五步：
解析路径 → 读 config → 在 CPU 上建出随机权重结构 → 逐参数拷贝 → 整体搬到设备。
"""

import json
from abc import ABC, abstractmethod
from collections.abc import Generator
from pathlib import Path

import torch
from tqdm import tqdm

from minillm.config import ModelConfig
from minillm.distributed.switch import get_tp_context, use_tp
from minillm.models import get_config_class, get_model_class
from minillm.models.base_model import BaseModel
from minillm.utils import init_logger, resolve_dtype, resolve_model_path, validate_model_directory

logger = init_logger(__name__)

__all__ = [
    "BaseModelLoader",
    "DefaultModelLoader",
    "ConfigurationError",
    "ModelLoaderError",
    "ModelNotFoundError",
    "WeightLoadingError",
    "ArchitectureNotSupportedError",
    "find_weight_files",
    "load_model",
]


# ============================================================================
# 异常
# ============================================================================


class ModelLoaderError(Exception):
    """Model Loader基础异常"""


class ModelNotFoundError(ModelLoaderError):
    """模型未找到"""


class ConfigurationError(ModelLoaderError):
    """配置错误"""


class WeightLoadingError(ModelLoaderError):
    """权重加载错误"""


class ArchitectureNotSupportedError(ModelLoaderError):
    """不支持的架构"""


def find_weight_files(model_path: str) -> tuple[list[str], str]:
    """
    查找权重文件

    Returns:
        (weight_files, format)  # format: "safetensors" or "pytorch"
    """
    model_dir = Path(model_path)

    # 1. 查找所有safetensors文件
    safetensors_files = sorted(str(f) for f in model_dir.glob("*.safetensors"))

    if safetensors_files:
        # 2. 如果有多个文件，检查是否有index.json
        if len(safetensors_files) > 1:
            index_file = model_dir / "model.safetensors.index.json"
            if index_file.exists():
                safetensors_files = filter_files_by_index(safetensors_files, str(index_file))

        return safetensors_files, "safetensors"

    # 3. 回退到.bin文件
    bin_files = sorted(str(f) for f in model_dir.glob("*.bin"))
    if bin_files:
        return bin_files, "pytorch"

    raise FileNotFoundError(f"No weight files found in {model_path}")


def filter_files_by_index(files: list[str], index_path: str) -> list[str]:
    """根据index.json过滤文件，避免重复"""
    with Path(index_path).open() as f:
        index = json.load(f)

    # 获取weight_map中提到的所有文件名
    mentioned_files = set(index["weight_map"].values())

    # 过滤
    filtered = []
    for file in files:
        basename = Path(file).name
        if basename in mentioned_files:
            filtered.append(file)

    return sorted(filtered)


def safetensors_weights_iterator(
    files: list[str], show_progress: bool = True
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """SafeTensors权重迭代器"""
    try:
        from safetensors import safe_open
    except ImportError as err:
        raise ImportError("safetensors is required. Install with: pip install safetensors") from err

    file_iter = tqdm(files, desc="Loading weights") if show_progress else files

    for file_path in file_iter:
        with safe_open(file_path, framework="pt", device="cpu") as f:
            for key in f.keys():  # noqa: SIM118 - safe_open object is not iterable, .keys() is required
                tensor = f.get_tensor(key)
                yield (key, tensor)


def pytorch_weights_iterator(
    files: list[str], show_progress: bool = True
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """PyTorch权重迭代器"""
    import torch

    file_iter = tqdm(files, desc="Loading weights") if show_progress else files

    for file_path in file_iter:
        state_dict = torch.load(file_path, map_location="cpu")

        yield from state_dict.items()

        # 帮助GC
        del state_dict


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


class DefaultModelLoader(BaseModelLoader):
    """默认模型加载器：支持SafeTensors和PyTorch格式"""

    def load_weights(self, model: BaseModel, model_config: ModelConfig) -> None:
        """加载权重"""
        # 1. 查找权重文件
        weight_files, format_type = find_weight_files(model_config.model_path)
        logger.info(f"Found {len(weight_files)} weight file(s) (format: {format_type})")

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
        self, model: BaseModel, loaded_params: set[str], hf_provided_weights: set[str]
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
            if param.endswith(".bias") and (
                "ln_" in param or "ln_f" in param or "layernorm" in param.lower() or "norm" in param
            ):
                acceptable_missing.add(param)
                logger.debug(f"Acceptable missing bias: {param}")

        if acceptable_missing:
            logger.warning(f"Model parameters are missing from HF weights: {acceptable_missing}")
        # 真正缺失的参数（严重问题）
        critical_missing = missing_params - acceptable_missing

        if critical_missing:
            raise WeightLoadingError(
                f"Model parameters not loaded from HF weights: {critical_missing}"
            )

        # 检查2: HF提供了哪些权重我们没用上（这是关键检查！）
        # 需要通过模型的映射函数来判断；没有实现该函数的模型跳过此检查
        unused_hf_weights = set()

        map_weight_name = getattr(model, "_map_weight_name", None)

        if map_weight_name is None:
            logger.debug(
                f"{type(model).__name__} has no _map_weight_name, skipping unused-weight check"
            )
        else:
            for hf_name in hf_provided_weights:
                our_name = map_weight_name(hf_name)

                # 如果映射返回None，说明这个权重被模型主动跳过（比如不需要的权重）
                if our_name is None:
                    logger.debug(
                        f"HF weight {hf_name} is not used by the model. "
                        f"This might indicate a mapping issue or missing parameters in model definition."
                    )

                # 如果映射后的名称不在已加载列表中，说明有问题
                if our_name not in loaded_params:
                    unused_hf_weights.add(hf_name)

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
        logger.info("Validation summary:")
        logger.info(f"  - HF provided: {len(hf_provided_weights)} weights")
        logger.info(f"  - Model loaded: {len(loaded_params)} parameters")
        logger.info(f"  - Acceptable missing: {len(acceptable_missing)} (e.g., LayerNorm bias)")
        if unused_hf_weights:
            logger.info(f"  - Unused HF weights: {len(unused_hf_weights)} ⚠️")


# ============================================================================
# 便捷入口
# ============================================================================


def load_model(
    model_path: str,
    device: str = "cuda",
    dtype: torch.dtype | None = None,
    **kwargs,
):
    """
    加载模型的便捷函数

    Args:
        model_path: 模型路径或 HuggingFace ID
        device: 目标设备 ("cuda", "cpu")
        dtype: 目标数据类型；None 时使用 config 中的 torch_dtype
        **kwargs: 其他加载器参数（如 tp_rank, tp_size）

    Returns:
        加载完成的模型

    Example:
        >>> from minillm import load_model
        >>> model = load_model("Qwen/Qwen-1_8B", device="cuda")
        >>> model = load_model("Qwen/Qwen-1_8B", device="cuda", dtype=torch.float32)
    """
    loader = DefaultModelLoader(**kwargs)
    return loader.load_model(model_path, device=device, dtype=dtype)
