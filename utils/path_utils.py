import os
from typing import Tuple

def resolve_model_path(model_path: str) -> str:
    """
    解析模型路径

    逻辑:
    1. 如果是本地目录，返回绝对路径
    2. 否则当作HuggingFace ID（Week 9暂不实现下载，抛异常提示）
    """
    # 展开用户目录
    model_path = os.path.expanduser(model_path)

    # 处理相对路径
    if model_path.startswith("./") or model_path.startswith("../"):
        model_path = os.path.abspath(model_path)

    # 检查是否是本地目录
    if os.path.isdir(model_path):
        return model_path

    # Week 9: HuggingFace ID需要手动下载
    raise ValueError(
        f"Model path '{model_path}' not found locally.\n"
        f"For Week 9, please download the model manually:\n"
        f"  from transformers import AutoModel\n"
        f"  AutoModel.from_pretrained('{model_path}')\n"
        f"Then use the local cache path."
    )

def validate_model_directory(model_path: str) -> Tuple[bool, str]:
    """
    验证模型目录是否完整

    Returns:
        (is_valid, error_message)
    """
    # 检查config.json
    config_file = os.path.join(model_path, "config.json")
    if not os.path.exists(config_file):
        return False, f"Missing config.json in {model_path}"

    # 检查是否有权重文件
    import glob
    safetensors_files = glob.glob(os.path.join(model_path, "*.safetensors"))
    bin_files = glob.glob(os.path.join(model_path, "*.bin"))

    if not safetensors_files and not bin_files:
        return False, f"No weight files (.safetensors or .bin) found in {model_path}"

    return True, ""
