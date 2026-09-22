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

from minillm.server.routes import ENABLE_CHAT_API

# chat 接口当前整体停用（minillm/server/routes.py 的 ENABLE_CHAT_API=False）：
# 停用期间聊天相关用例自动跳过，接口恢复后无需改动即可继续生效。
chat_api_required = pytest.mark.skipif(not ENABLE_CHAT_API, reason="Chat API 已停用")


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

    @chat_api_required
    def test_chinese_conversation(self, http_test_client):
        """测试中文对话的语义正确性"""
        print("\n" + "=" * 60)
        print("测试：中文对话")

        response = http_test_client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen",
                "messages": [
                    {"role": "user", "content": "你好，请介绍一下你自己"},
                ],
                "max_tokens": 80,
                "temperature": 0.2,  # 低温度提高稳定性
            },
        )

        assert response.status_code == 200
        result = response.json()
        content = result["choices"][0]["message"]["content"]

        print(f"生成内容: {content}")

        # 验证：应该包含自我介绍相关的词汇
        keywords = ["助手", "AI", "模型", "Qwen", "帮助", "回答", "问题"]
        has_keyword, matched = check_contains_any(content, keywords)

        assert has_keyword, f"回复应包含以下任意关键词: {keywords}，但都未找到"
        assert check_min_length(content, 10), "回复长度太短"
        assert check_no_repetition(content), "回复包含过度重复内容"

        print(f"✓ 通过（匹配到关键词: {matched}）")

    @chat_api_required
    def test_english_conversation(self, http_test_client):
        """测试英文对话的语义正确性"""
        print("\n" + "=" * 60)
        print("测试：英文对话")

        response = http_test_client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen",
                "messages": [
                    {"role": "user", "content": "Hello! What can you help me with?"},
                ],
                "max_tokens": 80,
                "temperature": 0.2,
            },
        )

        assert response.status_code == 200
        result = response.json()
        content = result["choices"][0]["message"]["content"]

        print(f"生成内容: {content}")

        # 验证：应该包含帮助或能力相关的词汇
        keywords = ["help", "assist", "can", "answer", "question", "provide", "information"]
        has_keyword, matched = check_contains_any(content, keywords, case_sensitive=False)

        assert has_keyword, f"回复应包含以下任意关键词: {keywords}，但都未找到"
        assert check_min_length(content, 10), "回复长度太短"

        print(f"✓ 通过（匹配到关键词: {matched}）")

    def test_math_reasoning(self, http_test_client):
        """测试数学推理能力"""
        print("\n" + "=" * 60)
        print("测试：数学推理")

        response = http_test_client.post(
            "/v1/completions",
            json={
                "model": "qwen",
                "prompt": "What is 2+2? Answer:",
                "max_tokens": 10,
                "temperature": 0.0,  # 贪心解码确保确定性
            },
        )

        assert response.status_code == 200
        result = response.json()
        content = result["choices"][0]["text"]

        print(f"生成内容: {content}")

        # 验证：应该包含答案 "4"
        assert "4" in content, f"数学问题 2+2 的答案应包含 '4'，但生成内容为: {content}"

        print("✓ 通过（正确回答数学问题）")

    @chat_api_required
    def test_code_generation(self, http_test_client):
        """测试代码生成能力"""
        print("\n" + "=" * 60)
        print("测试：代码生成")

        response = http_test_client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen",
                "messages": [
                    {"role": "user", "content": "Write a Python function to add two numbers"},
                ],
                "max_tokens": 100,
                "temperature": 0.2,
            },
        )

        assert response.status_code == 200
        result = response.json()
        content = result["choices"][0]["message"]["content"]

        print(f"生成内容: {content}")

        # 验证：应该包含 Python 代码相关的关键词
        keywords = ["def", "return", "add", "python", "function", "+"]
        has_keyword, matched = check_contains_any(content, keywords, case_sensitive=False)

        assert has_keyword, f"代码生成应包含以下任意关键词: {keywords}，但都未找到"
        assert check_min_length(content, 15), "生成的代码太短"

        print(f"✓ 通过（匹配到关键词: {matched}）")

    def test_knowledge_qa(self, http_test_client):
        """测试知识问答能力"""
        print("\n" + "=" * 60)
        print("测试：知识问答")

        response = http_test_client.post(
            "/v1/completions",
            json={
                "model": "qwen",
                "prompt": "The capital of France is",
                "max_tokens": 20,
                "temperature": 0.0,
            },
        )

        assert response.status_code == 200
        result = response.json()
        content = result["choices"][0]["text"]

        print(f"生成内容: {content}")

        # 验证：应该包含 "Paris" 或 "巴黎"
        keywords = ["Paris", "巴黎"]
        has_keyword, matched = check_contains_any(content, keywords, case_sensitive=False)

        assert has_keyword, f"法国首都问题应包含 'Paris' 或 '巴黎'，但生成内容为: {content}"

        print(f"✓ 通过（匹配到: {matched}）")

    @chat_api_required
    def test_chinese_knowledge_qa(self, http_test_client):
        """测试中文知识问答"""
        print("\n" + "=" * 60)
        print("测试：中文知识问答")

        response = http_test_client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen",
                "messages": [
                    {"role": "user", "content": "中国的首都是哪里？"},
                ],
                "max_tokens": 30,
                "temperature": 0.1,
            },
        )

        assert response.status_code == 200
        result = response.json()
        content = result["choices"][0]["message"]["content"]

        print(f"生成内容: {content}")

        # 验证：应该包含 "北京" 或 "Beijing"
        keywords = ["北京", "Beijing"]
        has_keyword, matched = check_contains_any(content, keywords)

        assert has_keyword, f"中国首都问题应包含 '北京' 或 'Beijing'，但生成内容为: {content}"

        print(f"✓ 通过（匹配到: {matched}）")

    @chat_api_required
    def test_logical_reasoning(self, http_test_client):
        """测试逻辑推理能力"""
        print("\n" + "=" * 60)
        print("测试：逻辑推理")

        response = http_test_client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen",
                "messages": [
                    {
                        "role": "user",
                        "content": "If all cats are animals, and Tom is a cat, what is Tom?",
                    },
                ],
                "max_tokens": 50,
                "temperature": 0.2,
            },
        )

        assert response.status_code == 200
        result = response.json()
        content = result["choices"][0]["message"]["content"]

        print(f"生成内容: {content}")

        # 验证：应该包含 "animal" 或 "cat" 相关词汇（回答 cat 也是合理的）
        keywords = ["animal", "动物", "cat", "猫"]
        has_keyword, matched = check_contains_any(content, keywords, case_sensitive=False)

        assert has_keyword, f"逻辑推理应得出 Tom 的类别，但生成内容为: {content}"
        assert check_min_length(content, 5), "回复长度太短"

        print(f"✓ 通过（匹配到: {matched}）")

    @chat_api_required
    def test_streaming_semantic_quality(self, http_test_client):
        """测试流式输出的语义质量"""
        print("\n" + "=" * 60)
        print("测试：流式输出语义质量")

        response = http_test_client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen",
                "messages": [
                    {"role": "user", "content": "请用一句话介绍Python编程语言"},
                ],
                "max_tokens": 60,
                "temperature": 0.2,
                "stream": True,
            },
        )

        assert response.status_code == 200

        # 收集流式输出的内容
        full_content = ""
        chunk_count = 0

        for line in response.iter_lines():
            if not line:
                continue

            # TestClient 返回的是字符串，不需要 decode
            if isinstance(line, bytes):
                line = line.decode("utf-8")

            if not line.startswith("data: "):
                continue

            data = line[6:]  # 移除 "data: " 前缀
            if data == "[DONE]":
                break

            import json

            chunk = json.loads(data)
            if "choices" in chunk and len(chunk["choices"]) > 0:
                delta = chunk["choices"][0].get("delta", {})
                if "content" in delta and delta["content"] is not None:
                    full_content += delta["content"]
                    chunk_count += 1

        print(f"收到 {chunk_count} 个数据块")
        print(f"完整内容: {full_content}")

        # 验证：应该包含 Python 相关的词汇
        keywords = ["Python", "编程", "语言", "program", "code"]
        has_keyword, matched = check_contains_any(full_content, keywords, case_sensitive=False)

        assert has_keyword, f"Python 介绍应包含相关关键词，但生成内容为: {full_content}"
        assert check_min_length(full_content, 10), "流式输出内容太短"
        assert chunk_count > 0, "应该收到至少一个数据块"

        print(f"✓ 通过（匹配到关键词: {matched}，收到 {chunk_count} 个数据块）")

    def test_streaming_chinese_no_mojibake(self, http_test_client):
        """测试流式输出中文字符不会出现乱码（Mojibake）

        问题场景：某些中文字符（如"北"、"广"、"深"）在 Qwen tokenizer 中
        被编码成多个 byte-level token。如果直接逐 token 解码，会产生不完整
        的 UTF-8 序列，显示为 �（替换字符 U+FFFD）。

        例如：
        - '北' = tokens [94305, 245]
        - '广' = tokens [74577, 123]
        - '深' = tokens [6567, 115, 109]

        解决方案：累积所有已生成 token 的原始字节，使用 errors='ignore' 解码，
        通过增量计算得到每个 chunk 的输出文本。

        本测试验证流式输出的语义质量：确保中文字符正确显示，没有乱码。
        """
        print("\n" + "=" * 60)
        print("测试：流式输出中文无乱码")

        response = http_test_client.post(
            "/v1/completions",
            json={
                "model": "qwen",
                "prompt": "中国的首都是",
                "max_tokens": 50,
                "temperature": 0.0,
                "stream": True,
            },
        )

        assert response.status_code == 200

        # 收集流式输出的所有文本块
        text_chunks = []
        for line in response.iter_lines():
            if not line:
                continue

            if isinstance(line, bytes):
                line = line.decode("utf-8")

            if not line.startswith("data: "):
                continue

            data = line[6:]  # 移除 "data: " 前缀
            if data == "[DONE]":
                break

            import json

            chunk = json.loads(data)
            if "choices" in chunk and len(chunk["choices"]) > 0:
                text = chunk["choices"][0].get("text", "")
                if text:
                    text_chunks.append(text)

        # 拼接完整文本
        full_text = "".join(text_chunks)

        print(f"收到 {len(text_chunks)} 个文本块")
        print(f"完整内容: {full_text[:100]}...")

        # 验证 1：不应该包含替换字符 �（U+FFFD）
        assert "�" not in full_text, f"流式输出包含乱码字符 �: {repr(full_text)}"

        # 验证 2：应该包含预期的中文字符（根据 prompt，模型很可能生成"北京"）
        expected_words = ["北京", "京", "北"]
        has_expected = any(word in full_text for word in expected_words)
        assert has_expected, f"输出中没有找到预期的中文字符 {expected_words}: {full_text}"

        # 验证 3：所有字符都应该是有效的 UTF-8
        try:
            full_text.encode("utf-8")
        except UnicodeEncodeError as e:
            pytest.fail(f"流式输出包含无效的 UTF-8 字符: {e}")

        # 验证 4：应该包含常见的中文词汇（确保语义质量）
        common_keywords = ["北京", "上海", "广州", "深圳", "首都", "答案"]
        found_keywords = [kw for kw in common_keywords if kw in full_text]

        assert len(found_keywords) > 0, f"输出应包含常见中文词汇，但未找到: {full_text}"

        print(f"✓ 通过（无乱码，找到关键词: {found_keywords}）")

    @chat_api_required
    def test_multi_turn_conversation(self, http_test_client):
        """测试多轮对话的语义连贯性"""
        print("\n" + "=" * 60)
        print("测试：多轮对话连贯性")

        response = http_test_client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen",
                "messages": [
                    {"role": "user", "content": "我喜欢吃苹果"},
                    {"role": "assistant", "content": "苹果是一种很健康的水果，富含维生素和纤维。"},
                    {"role": "user", "content": "它有什么营养价值？"},
                ],
                "max_tokens": 80,
                "temperature": 0.2,
            },
        )

        assert response.status_code == 200
        result = response.json()
        content = result["choices"][0]["message"]["content"]

        print(f"生成内容: {content}")

        # 验证：回复应该与苹果的营养价值相关
        keywords = ["维生素", "营养", "健康", "纤维", "vitamin", "nutrient", "fiber"]
        has_keyword, matched = check_contains_any(content, keywords, case_sensitive=False)

        assert has_keyword, f"回复应与苹果营养价值相关，但生成内容为: {content}"
        assert check_min_length(content, 15), "回复长度太短"

        print(f"✓ 通过（匹配到关键词: {matched}）")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s", "-m", "semantic"])
