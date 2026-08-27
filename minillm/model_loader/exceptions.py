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
