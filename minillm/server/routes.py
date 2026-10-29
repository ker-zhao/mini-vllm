"""API routes for miniLLM server."""

import time

from fastapi import APIRouter, HTTPException
from sse_starlette.sse import EventSourceResponse

from minillm.server.dependencies import get_inference_service, get_model_manager
from minillm.server.schemas import (
    CompletionRequest,
    CompletionResponse,
    CompletionResponseChoice,
    CompletionStreamResponse,
    CompletionUsage,
    HealthResponse,
    ModelCard,
    ModelList,
    StatsResponse,
)

router = APIRouter()

# 内部 finish_reason → OpenAI 规范取值
# 内部值：eos（自然结束）/ stop_token（命中 stop）/ max_tokens（达到 max_tokens）/
# length（达到 max_model_len）/ aborted（请求被中止）；对外只暴露 OpenAI 的 stop / length。
OPENAI_FINISH_REASONS: dict[str, str] = {
    "eos": "stop",
    "stop_token": "stop",
    "aborted": "stop",
    "max_tokens": "length",
    "length": "length",
}


def _to_openai_finish_reason(finish_reason: str | None) -> str | None:
    """把内部 finish_reason 映射为 OpenAI 规范取值（stop / length）。

    未登记的取值原样返回，避免吞掉未知状态。
    """
    if finish_reason is None:
        return None
    return OPENAI_FINISH_REASONS.get(finish_reason, finish_reason)


def _encode_stop_sequences(stop, tokenizer) -> list[list[int]] | None:
    """把 stop 参数编码为停止 token 序列列表

    支持单个字符串或字符串数组；每个字符串编码成一个 token 序列，
    匹配时按序列整体比对（而非命中其中任意一个 token）。

    Args:
        stop: stop 参数，str / list[str] / None
        tokenizer: TokenizerWrapper

    Returns:
        停止 token 序列列表；未指定 stop 时返回 None
    """
    if not stop:
        return None

    stops = [stop] if isinstance(stop, str) else list(stop)
    sequences = []
    for text in stops:
        if not text:
            continue
        # add_special_tokens=False：停止字符串本身不该被前后缀修饰
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        if token_ids:
            sequences.append(token_ids)

    return sequences or None


async def _stream_completion(
    inference_service,
    request_data: CompletionRequest,
    prompt: str,
    stop_sequences: list[list[int]] | None,
    model_name: str,
):
    """流式 completion 生成器"""
    request_id = f"cmpl-{int(time.time() * 1000)}"
    created = int(time.time())

    # 生成 tokens
    for chunk in inference_service.generate_stream(
        prompt=prompt,
        max_tokens=request_data.max_tokens,
        temperature=request_data.temperature,
        top_p=request_data.top_p,
        top_k=request_data.top_k,
        stop_sequences=stop_sequences,
        request_id=request_id,
    ):
        if chunk["finish_reason"] is None:
            # 正常 token
            text = chunk["token_text"]
            if request_data.echo and chunk.get("is_first_token", False):
                # 如果是第一个 token 且需要 echo，包含 prompt
                text = prompt + text

            stream_chunk = CompletionStreamResponse(
                id=request_id,
                created=created,
                model=model_name,
                choices=[
                    CompletionResponseChoice(
                        index=0,
                        text=text,
                        finish_reason=None,
                    )
                ],
            )
            yield {"data": stream_chunk.model_dump_json()}
        else:
            # 最后一个 chunk
            final_chunk = CompletionStreamResponse(
                id=request_id,
                created=created,
                model=model_name,
                choices=[
                    CompletionResponseChoice(
                        index=0,
                        text="",
                        finish_reason=_to_openai_finish_reason(chunk["finish_reason"]),
                    )
                ],
            )
            yield {"data": final_chunk.model_dump_json()}

    # 结束标记
    yield {"data": "[DONE]"}


# ============================================================================
# Completion API
# ============================================================================


@router.post("/v1/completions", response_model=CompletionResponse)
async def completions(request: CompletionRequest):
    """
    Completion API (OpenAI compatible)

    支持流式和非流式输出
    """
    try:
        inference_service = get_inference_service()
        model_manager = get_model_manager()

        # 处理单个或批量 prompt
        prompts = [request.prompt] if isinstance(request.prompt, str) else request.prompt

        # 处理 stop
        stop_sequences = _encode_stop_sequences(request.stop, model_manager.tokenizer)

        # 流式输出只支持单个 prompt
        if request.stream:
            if len(prompts) > 1:
                raise HTTPException(
                    status_code=400, detail="Stream mode does not support batch prompts"
                )

            return EventSourceResponse(
                _stream_completion(
                    inference_service=inference_service,
                    request_data=request,
                    prompt=prompts[0],
                    stop_sequences=stop_sequences,
                    model_name=model_manager.model_name,
                )
            )

        if len(prompts) > 1:
            # 批量处理
            results = inference_service.generate_batch(
                prompts=prompts,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                top_k=request.top_k,
                stop_sequences=stop_sequences,
            )

            # 构建响应
            choices = []
            total_prompt_tokens = 0
            total_completion_tokens = 0

            for i, result in enumerate(results):
                text = result["generated_text"]
                if request.echo:
                    text = result["prompt"] + text

                choices.append(
                    CompletionResponseChoice(
                        index=i,
                        text=text,
                        finish_reason=_to_openai_finish_reason(result["finish_reason"]),
                    )
                )
                total_prompt_tokens += result.get("num_prompt_tokens", 0)
                total_completion_tokens += result["num_generated_tokens"]

            return CompletionResponse(
                id=results[0]["request_id"],
                created=int(time.time()),
                model=model_manager.model_name,
                choices=choices,
                usage=CompletionUsage(
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                    total_tokens=total_prompt_tokens + total_completion_tokens,
                ),
            )

        # 单个处理
        result = inference_service.generate(
            prompt=prompts[0],
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
            stop_sequences=stop_sequences,
        )

        text = result["generated_text"]
        if request.echo:
            text = result["prompt"] + text

        return CompletionResponse(
            id=result["request_id"],
            created=int(time.time()),
            model=model_manager.model_name,
            choices=[
                CompletionResponseChoice(
                    index=0,
                    text=text,
                    finish_reason=_to_openai_finish_reason(result["finish_reason"]),
                )
            ],
            usage=CompletionUsage(
                prompt_tokens=result["num_prompt_tokens"],
                completion_tokens=result["num_generated_tokens"],
                total_tokens=result["num_prompt_tokens"] + result["num_generated_tokens"],
            ),
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


# ============================================================================
# Models API
# ============================================================================


@router.get("/v1/models", response_model=ModelList)
async def list_models():
    """列出可用模型"""
    try:
        model_manager = get_model_manager()

        return ModelList(
            data=[
                ModelCard(
                    id=model_manager.model_name,
                    created=int(time.time()),
                )
            ]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/v1/models/{model_id}", response_model=ModelCard)
async def get_model(model_id: str):
    """获取模型信息"""
    try:
        model_manager = get_model_manager()

        if model_id != model_manager.model_name:
            raise HTTPException(status_code=404, detail=f"Model {model_id} not found")

        return ModelCard(
            id=model_manager.model_name,
            created=int(time.time()),
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


# ============================================================================
# Health & Stats
# ============================================================================


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """健康检查"""
    try:
        model_manager = get_model_manager()
        health = model_manager.health_check()

        return HealthResponse(
            status=health["status"],
            model=health.get("model_name"),
            device=health.get("device"),
        )
    except Exception:
        return HealthResponse(status="unhealthy")


@router.get("/stats", response_model=StatsResponse)
async def get_stats():
    """获取统计信息"""
    try:
        inference_service = get_inference_service()
        stats = inference_service.get_stats()

        return StatsResponse(engine=stats["engine"], service=stats["service"])
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/stats/reset")
async def reset_stats():
    """重置统计信息"""
    try:
        inference_service = get_inference_service()
        inference_service.reset_stats()
        return {"message": "Stats reset successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e
