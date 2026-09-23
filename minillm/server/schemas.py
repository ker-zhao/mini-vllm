"""Pydantic schemas for API requests and responses (OpenAI compatible)."""

from typing import Literal

from pydantic import BaseModel, Field

# ============================================================================
# Chat Completion API (OpenAI compatible)
# ============================================================================


class ChatMessage(BaseModel):
    """聊天消息"""

    role: Literal["system", "user", "assistant"] = Field(..., description="消息角色")
    content: str = Field(..., description="消息内容")


class ChatCompletionRequest(BaseModel):
    """Chat Completion 请求"""

    model: str = Field(..., description="模型名称")
    messages: list[ChatMessage] = Field(..., min_length=1, description="对话历史")
    max_tokens: int = Field(default=128, ge=1, le=2048, description="最大生成 token 数")
    temperature: float = Field(default=1.0, ge=0, le=2.0, description="温度参数")
    top_p: float = Field(default=1.0, ge=0, le=1.0, description="Top-p 采样")
    top_k: int = Field(default=-1, ge=-1, description="Top-k 采样")
    stream: bool = Field(default=False, description="是否流式输出")
    stop: str | list[str] | None = Field(default=None, description="停止字符串")
    n: int = Field(default=1, ge=1, le=1, description="生成数量(当前仅支持1)")


class ChatCompletionResponseChoice(BaseModel):
    """Chat Completion 响应选项"""

    index: int = Field(..., description="选项索引")
    message: ChatMessage = Field(..., description="生成的消息")
    finish_reason: str | None = Field(None, description="完成原因（OpenAI 规范：stop / length）")


class ChatCompletionResponseUsage(BaseModel):
    """Token 使用统计"""

    prompt_tokens: int = Field(..., description="输入 token 数")
    completion_tokens: int = Field(..., description="生成 token 数")
    total_tokens: int = Field(..., description="总 token 数")


class ChatCompletionResponse(BaseModel):
    """Chat Completion 响应"""

    id: str = Field(..., description="请求 ID")
    object: str = Field(default="chat.completion", description="对象类型")
    created: int = Field(..., description="创建时间戳")
    model: str = Field(..., description="模型名称")
    choices: list[ChatCompletionResponseChoice] = Field(..., description="生成选项")
    usage: ChatCompletionResponseUsage = Field(..., description="Token 使用统计")


# 流式响应
class ChatCompletionStreamResponseDelta(BaseModel):
    """流式响应增量"""

    role: str | None = Field(None, description="角色")
    content: str | None = Field(None, description="内容增量")


class ChatCompletionStreamResponseChoice(BaseModel):
    """流式响应选项"""

    index: int = Field(..., description="选项索引")
    delta: ChatCompletionStreamResponseDelta = Field(..., description="增量内容")
    finish_reason: str | None = Field(None, description="完成原因（OpenAI 规范：stop / length）")


class ChatCompletionStreamResponse(BaseModel):
    """Chat Completion 流式响应"""

    id: str = Field(..., description="请求 ID")
    object: str = Field(default="chat.completion.chunk", description="对象类型")
    created: int = Field(..., description="创建时间戳")
    model: str = Field(..., description="模型名称")
    choices: list[ChatCompletionStreamResponseChoice] = Field(..., description="生成选项")


# ============================================================================
# Completion API (OpenAI compatible)
# ============================================================================


class CompletionRequest(BaseModel):
    """Completion 请求"""

    model: str = Field(..., description="模型名称")
    prompt: str | list[str] = Field(..., description="输入提示")
    max_tokens: int = Field(default=128, ge=1, le=2048, description="最大生成 token 数")
    temperature: float = Field(default=1.0, ge=0, le=2.0, description="温度参数")
    top_p: float = Field(default=0.95, ge=0, le=1.0, description="Top-p 采样")
    top_k: int = Field(default=-1, ge=-1, description="Top-k 采样")
    stream: bool = Field(default=False, description="是否流式输出")
    stop: str | list[str] | None = Field(default=None, description="停止字符串")
    n: int = Field(default=1, ge=1, le=1, description="生成数量(当前仅支持1)")
    echo: bool = Field(default=False, description="是否回显输入")


class CompletionResponseChoice(BaseModel):
    """Completion 响应选项"""

    index: int = Field(..., description="选项索引")
    text: str = Field(..., description="生成的文本")
    finish_reason: str | None = Field(None, description="完成原因（OpenAI 规范：stop / length）")
    logprobs: dict | None = Field(None, description="Log 概率")


class CompletionResponse(BaseModel):
    """Completion 响应"""

    id: str = Field(..., description="请求 ID")
    object: str = Field(default="text_completion", description="对象类型")
    created: int = Field(..., description="创建时间戳")
    model: str = Field(..., description="模型名称")
    choices: list[CompletionResponseChoice] = Field(..., description="生成选项")
    usage: ChatCompletionResponseUsage = Field(..., description="Token 使用统计")


class CompletionStreamResponse(BaseModel):
    """Completion 流式响应（不需要 usage 字段）"""

    id: str = Field(..., description="请求 ID")
    object: str = Field(default="text_completion", description="对象类型")
    created: int = Field(..., description="创建时间戳")
    model: str = Field(..., description="模型名称")
    choices: list[CompletionResponseChoice] = Field(..., description="生成选项")


# ============================================================================
# Models API
# ============================================================================


class ModelCard(BaseModel):
    """模型信息卡片"""

    id: str = Field(..., description="模型 ID")
    object: str = Field(default="model", description="对象类型")
    created: int = Field(..., description="创建时间戳")
    owned_by: str = Field(default="miniLLM", description="拥有者")


class ModelList(BaseModel):
    """模型列表"""

    object: str = Field(default="list", description="对象类型")
    data: list[ModelCard] = Field(..., description="模型列表")


# ============================================================================
# Health & Stats
# ============================================================================


class HealthResponse(BaseModel):
    """健康检查响应"""

    status: str = Field(..., description="状态")
    model: str | None = Field(None, description="模型名称")
    device: str | None = Field(None, description="设备")


class StatsResponse(BaseModel):
    """统计信息响应"""

    engine: dict = Field(..., description="引擎统计")
    service: dict = Field(..., description="服务统计")


# ============================================================================
# Error Response
# ============================================================================


class ErrorDetail(BaseModel):
    """错误详情"""

    message: str = Field(..., description="错误消息")
    type: str = Field(..., description="错误类型")
    code: str | None = Field(None, description="错误代码")


class ErrorResponse(BaseModel):
    """错误响应"""

    error: ErrorDetail = Field(..., description="错误详情")
