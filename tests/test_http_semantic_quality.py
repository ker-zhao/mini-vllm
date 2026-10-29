"""
HTTP API 语义质量测试

测试通过 HTTP API 返回的生成内容的语义正确性，包括：
- 中文对话：测试中文回复的流畅性和相关性
- 英文对话：测试英文回复质量
- 数学推理：验证数学问题的回答
- 代码生成：验证代码片段的正确性
- 知识问答：测试常识性问题
- 逻辑推理：测试推理能力

与 test_http_integration.py 的区别：
- test_http_integration.py 测试 API 功能和技术正确性
- test_http_semantic_quality.py 测试生成内容的语义质量和内容正确性

使用共享的 http_test_client fixture，避免重复加载模型。
"""

import pytest

# ============================================================
# 辅助函数：语义验证
# ============================================================


def check_contains_any(
    text: str, keywords: list[str], case_sensitive: bool = False
) -> tuple[bool, list[str]]:
    """
    检查文本是否包含任意一个关键词

    Args:
        text: 要检查的文本
        keywords: 关键词列表
        case_sensitive: 是否区分大小写

    Returns:
        (是否包含, 匹配到的关键词列表)
    """
    if not case_sensitive:
        text = text.lower()
        keywords = [k.lower() for k in keywords]

    matched = [k for k in keywords if k in text]
    return len(matched) > 0, matched


def check_min_length(text: str, min_length: int) -> bool:
    """检查文本长度是否满足最小要求"""
    return len(text.strip()) >= min_length


def check_no_repetition(text: str, max_repeat: int = 5) -> bool:
    """检查文本中是否有过度重复（简化版）"""
    # 检查单字符重复
    return all(len(set(text[i : i + max_repeat + 1])) != 1 for i in range(len(text) - max_repeat))


# ============================================================
# 测试类：HTTP API 语义质量
# ============================================================


@pytest.mark.slow
@pytest.mark.semantic
class TestHTTPSemanticQuality:
    """测试 HTTP API 返回内容的语义质量"""
