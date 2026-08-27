class ModelLoaderError(Exception):
    """Model Loader基础异常"""
    pass

class ModelNotFoundError(ModelLoaderError):
    """模型未找到"""
    pass

class ConfigurationError(ModelLoaderError):
    """配置错误"""
    pass

class WeightLoadingError(ModelLoaderError):
    """权重加载错误"""
    pass

class ArchitectureNotSupportedError(ModelLoaderError):
    """不支持的架构"""
    pass
