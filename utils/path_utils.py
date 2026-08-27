from pathlib import Path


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
