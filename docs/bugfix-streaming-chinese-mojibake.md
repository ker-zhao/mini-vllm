# 修复：流式 Completion 中文字符乱码问题

## 问题描述

在流式输出中，某些中文字符显示为乱码 `�`（Unicode 替换字符 U+FFFD）。

### 症状示例

```
（　　）
A. ��京      # 应该是"北京"
B. 上海
C. ��州      # 应该是"广州"
D. ���圳     # 应该是"深圳"
```

## 根本原因

Qwen tokenizer 使用 **byte-level 编码**，某些中文字符被编码成多个 token：

- `'北'` = tokens `[94305, 245]`
- `'广'` = tokens `[74577, 123]`
- `'深'` = tokens `[6567, 115, 109]`

之前的实现在 `inference_service.py` 中逐个解码 token：

```python
# ❌ 错误的实现
for token_id, logprob in self.engine.generate_stream(request):
    token_text = self.tokenizer.decode([token_id])  # 单独解码会产生乱码
    yield {"token_text": token_text, ...}
```

当单独解码 `[94305]` 时，得到的是不完整的 UTF-8 字节序列 `b' \xe5\x8c'`，
显示为 `' �'`。只有当解码完整的 `[94305, 245]` 时才能得到正确的 `' 北'`。

## 解决方案

### 核心思路

1. **检测 tokenizer 类型**：判断是否为 byte-level tokenizer
2. **累积字节**：将所有已生成 token 转换为原始字节并累积
3. **容错解码**：使用 `errors='ignore'` 解码，忽略不完整的 UTF-8 序列
4. **增量输出**：通过 `当前文本 - 之前文本` 计算每个 chunk 的增量

### 实现代码

```python
# ✅ 正确的实现
generated_token_ids = []
previous_text = ""

has_byte_tokens = hasattr(self.tokenizer.tokenizer, "convert_ids_to_tokens")

for token_id, logprob in self.engine.generate_stream(request):
    generated_token_ids.append(token_id)

    if has_byte_tokens:
        # 获取所有 token 的原始字节
        all_token_bytes = self.tokenizer.tokenizer.convert_ids_to_tokens(
            generated_token_ids
        )
        accumulated_bytes = b"".join(
            token_item for token_item in all_token_bytes
            if isinstance(token_item, bytes)
        )

        # 容错解码，忽略不完整的 UTF-8
        current_text = accumulated_bytes.decode("utf-8", errors="ignore")

        # 计算增量
        token_text = current_text[len(previous_text):]
        previous_text = current_text
    else:
        # 普通 tokenizer 的回退方案
        current_text = self.tokenizer.decode(generated_token_ids)
        token_text = current_text[len(previous_text):]
        previous_text = current_text

    yield {"token_text": token_text, ...}
```

## 测试验证

在 `tests/test_http_semantic_quality.py` 中添加了专门的测试用例：

```python
def test_streaming_chinese_no_mojibake(self, http_test_client):
    """测试流式输出中文字符不会出现乱码"""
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

    # 收集所有文本块
    full_text = "".join(text_chunks)

    # 验证：不包含乱码
    assert "�" not in full_text

    # 验证：包含预期的中文字符
    assert any(word in full_text for word in ["北京", "京", "北"])

    # 验证：有效的 UTF-8 编码
    full_text.encode("utf-8")
```

## 影响范围

- **修改文件**：`minillm/service/inference_service.py`
- **影响功能**：流式 completion 和 chat completion
- **兼容性**：向后兼容，不影响非流式输出和其他 tokenizer

## 相关资源

- Commit: `3269e6d`
- 测试用例：`tests/test_http_semantic_quality.py::test_streaming_chinese_no_mojibake`
- 问题示例：`examples/http_client.py`
