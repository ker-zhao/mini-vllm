import os
import glob
import json
from typing import List, Tuple, Generator
import torch
from tqdm import tqdm

def find_weight_files(model_path: str) -> Tuple[List[str], str]:
    """
    查找权重文件

    Returns:
        (weight_files, format)  # format: "safetensors" or "pytorch"
    """
    # 1. 查找所有safetensors文件
    safetensors_files = sorted(glob.glob(
        os.path.join(model_path, "*.safetensors")
    ))

    if safetensors_files:
        # 2. 如果有多个文件，检查是否有index.json
        if len(safetensors_files) > 1:
            index_file = os.path.join(model_path, "model.safetensors.index.json")
            if os.path.exists(index_file):
                safetensors_files = filter_files_by_index(
                    safetensors_files, index_file
                )

        return safetensors_files, "safetensors"

    # 3. 回退到.bin文件
    bin_files = sorted(glob.glob(os.path.join(model_path, "*.bin")))
    if bin_files:
        return bin_files, "pytorch"

    raise FileNotFoundError(f"No weight files found in {model_path}")

def filter_files_by_index(
    files: List[str],
    index_path: str
) -> List[str]:
    """根据index.json过滤文件，避免重复"""
    with open(index_path, 'r') as f:
        index = json.load(f)

    # 获取weight_map中提到的所有文件名
    mentioned_files = set(index["weight_map"].values())

    # 过滤
    filtered = []
    for file in files:
        basename = os.path.basename(file)
        if basename in mentioned_files:
            filtered.append(file)

    return sorted(filtered)

def safetensors_weights_iterator(
    files: List[str],
    show_progress: bool = True
) -> Generator[Tuple[str, torch.Tensor], None, None]:
    """SafeTensors权重迭代器"""
    try:
        from safetensors import safe_open
    except ImportError:
        raise ImportError(
            "safetensors is required. Install with: pip install safetensors"
        )

    file_iter = tqdm(files, desc="Loading weights") if show_progress else files

    for file_path in file_iter:
        with safe_open(file_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                yield (key, tensor)

def pytorch_weights_iterator(
    files: List[str],
    show_progress: bool = True
) -> Generator[Tuple[str, torch.Tensor], None, None]:
    """PyTorch权重迭代器"""
    import torch

    file_iter = tqdm(files, desc="Loading weights") if show_progress else files

    for file_path in file_iter:
        state_dict = torch.load(file_path, map_location="cpu")

        for name, tensor in state_dict.items():
            yield (name, tensor)

        # 帮助GC
        del state_dict
