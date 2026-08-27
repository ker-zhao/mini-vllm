import json
from collections.abc import Generator
from pathlib import Path

import torch
from tqdm import tqdm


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
