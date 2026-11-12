"""零散工具：日志、dtype/device 解析、模型路径校验。"""

import logging
import sys
from pathlib import Path
from typing import Any, cast

import torch

__all__ = [
    "configure_logging",
    "get_parameter",
    "init_logger",
    "is_cuda_device",
    "resolve_device",
    "resolve_dtype",
    "resolve_model_path",
    "validate_model_directory",
]

# ============================================================================
# 日志
# ============================================================================

DEFAULT_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
DEFAULT_DATEFMT = "%Y-%m-%d %H:%M:%S"


def configure_logging(level: int = logging.INFO) -> None:
    """
    配置 root logger，让 :func:`logging.getLogger` 风格的模块日志可见。

    ``minivllm`` 里的模块有两类日志来源：引擎/调度器/服务层用
    ``logging.getLogger(__name__)``，它们只能经 root handler 输出；
    :func:`init_logger` 那批自带 handler。因此**每个进程入口都必须调用本函数**，
    否则前一类模块的 INFO 会被静默丢弃（``python -m minivllm.server`` 曾如此）。

    幂等：``basicConfig`` 在 root 已有 handler 时不做任何事。刻意不加 ``force=True``，
    否则会摘掉 pytest 等外部框架挂在 root 上的捕获 handler。
    """
    logging.basicConfig(
        level=level,
        format=DEFAULT_FORMAT,
        datefmt=DEFAULT_DATEFMT,
    )


def init_logger(name: str = "mini_inference_engine") -> logging.Logger:
    """初始化logger

    自带一个 stdout handler，并**关闭向 root 传播**：否则在同时配置了 root 的入口
    （CLI / 服务器）下，同一条日志会被自己的 handler 与 root 的 handler 各打印一次。
    代价是这类日志不再进入 pytest 的 caplog 捕获（当前没有测试依赖它）。
    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        logger.setLevel(logging.INFO)

        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(logging.INFO)

        formatter = logging.Formatter(DEFAULT_FORMAT, datefmt=DEFAULT_DATEFMT)
        handler.setFormatter(formatter)

        logger.addHandler(handler)

    # 放在 if 之外：重复调用时 handlers 已存在，仍要保证传播被关掉
    logger.propagate = False

    return logger


# ============================================================================
# dtype
# ============================================================================

DEFAULT_DTYPE = torch.float16


def resolve_dtype(
    dtype: torch.dtype | str | None,
    default: torch.dtype = DEFAULT_DTYPE,
    *,
    fallback_from: object | None = None,
) -> torch.dtype:
    """
    将 dtype 描述（torch.dtype 或字符串）解析为 torch.dtype。

    优先使用显式传入的 dtype；未提供时尝试从 fallback_from 的
    ``torch_dtype`` 属性读取；都拿不到则使用 default。

    Args:
        dtype: 显式 dtype，可为 torch.dtype、字符串或 None
        default: 兜底 dtype
        fallback_from: 用于回退读取 torch_dtype 的对象（如 model_config）

    Returns:
        解析出的 torch.dtype

    Example:
        >>> resolve_dtype(None, fallback_from=model_config)   # 用 config 的 torch_dtype
        torch.float16
        >>> resolve_dtype(torch.float32)
        torch.float32
    """
    if dtype is None and fallback_from is not None:
        dtype = getattr(fallback_from, "torch_dtype", None)

    if isinstance(dtype, torch.dtype):
        return dtype

    if isinstance(dtype, str):
        resolved = getattr(torch, dtype, None)
        if isinstance(resolved, torch.dtype):
            return resolved

    return default


# ============================================================================
# device
# ============================================================================


def resolve_device(arg: str, local_rank: int = 0) -> str:
    """
    把 ``--device`` 的取值解析成带序号的设备串。

    规则：
    - ``cuda``   → ``cuda:{local_rank}``：多卡时"每进程一张卡"的标准行为
    - ``cuda:N`` → ``cuda:N``：**绝对**设备，所有 rank 都用它。
      这是单卡上模拟张量并行的入口（NCCL 会拒绝两个 rank 同卡，
      需配合 ``--tp-backend gloo``）
    - ``cpu``    → ``cpu``：所有 rank 共用 CPU

    Args:
        arg: 用户传入的设备字符串
        local_rank: 本进程在节点内的序号（张量并行时由 torchrun 提供）

    Returns:
        最终设备字符串

    Raises:
        ValueError: 设备字符串无法识别
    """
    if arg == "cpu":
        return "cpu"

    if arg == "cuda":
        return f"cuda:{local_rank}"

    if arg.startswith("cuda:"):
        suffix = arg[len("cuda:") :]
        if not suffix.isdigit():
            raise ValueError(f"无法识别的设备: {arg!r}，cuda 序号必须是整数")
        return arg

    raise ValueError(f"无法识别的设备: {arg!r}，可选 'cpu' / 'cuda' / 'cuda:N'")


def is_cuda_device(device: str) -> bool:
    """设备是否落在 CUDA 上（供需要区分 CPU/CUDA 的分支使用）"""
    return device.startswith("cuda") and torch.cuda.is_available()


# ============================================================================
# 模型路径
# ============================================================================


def resolve_model_path(model_path: str) -> str:
    """
    解析模型路径

    逻辑:
    1. 如果是本地目录，返回绝对路径
    2. 否则当作HuggingFace ID（Week 9暂不实现下载，抛异常提示）
    """
    # 展开用户目录
    path = Path(model_path).expanduser()

    # 处理相对路径
    if model_path.startswith(("./", "../")):
        path = path.resolve()

    # 检查是否是本地目录
    if path.is_dir():
        return str(path)

    # Week 9: HuggingFace ID需要手动下载
    raise ValueError(
        f"Model path '{model_path}' not found locally.\n"
        f"For Week 9, please download the model manually:\n"
        f"  from transformers import AutoModel\n"
        f"  AutoModel.from_pretrained('{model_path}')\n"
        f"Then use the local cache path."
    )


def validate_model_directory(model_path: str) -> tuple[bool, str]:
    """
    验证模型目录是否完整

    Returns:
        (is_valid, error_message)
    """
    model_dir = Path(model_path)

    # 检查config.json
    config_file = model_dir / "config.json"
    if not config_file.exists():
        return False, f"Missing config.json in {model_path}"

    # 检查是否有权重文件
    safetensors_files = list(model_dir.glob("*.safetensors"))
    bin_files = list(model_dir.glob("*.bin"))

    if not safetensors_files and not bin_files:
        return False, f"No weight files (.safetensors or .bin) found in {model_path}"

    return True, ""


def get_parameter(model: torch.nn.Module, name: str) -> torch.nn.Parameter:
    """按点分名称取参数，支持 ``layers.0.xxx`` 这种列表下标。

    权重加载器把 HF 名字映射成我们的参数名后，用它定位目标参数。

    Raises:
        AttributeError: 名字里有一段不是模型的属性
        IndexError: 名字里的下标越界
    """
    target: Any = model
    for part in name.split("."):
        target = target[int(part)] if part.isdigit() else getattr(target, part)
    return cast(torch.nn.Parameter, target)
