"""HTTP 路由：只做 OpenAI 协议映射，不含业务逻辑。

- 错误码由 `create_app` 里的全局 handler 统一处理（ValueError → 400）；
- tokenize / decode / 统计都在 `InferenceService`；
- 这里只负责：把请求字段翻译成 service 调用的参数、把结果拼成 OpenAI 形状。

内部 finish_reason（eos / stop_token / max_tokens / length / aborted）在
`OPENAI_FINISH_REASONS` 里映射成规范的 stop / length，是本文件唯一的知识点。
"""

import time

from fastapi import APIRouter, HTTPException
from sse_starlette.sse import EventSourceResponse

from minivllm.server.schemas import (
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
from minivllm.server.state import app_state, get_inference_service

router = APIRouter()

# 内部 finish_reason → OpenAI 规范取值；未登记的取值原样返回
OPENAI_FINISH_REASONS = {
    "eos": "stop",
    "stop_token": "stop",
    "aborted": "stop",
    "max_tokens": "length",
    "length": "length",
}


def _finish_reason(value: str | None) -> str | None:
    if value is None:
        return None
    return OPENAI_FINISH_REASONS.get(value, value)


def _now() -> int:
    return int(time.time())


def _usage(prompt_tokens: int, completion_tokens: int) -> CompletionUsage:
    return CompletionUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )


def _encode_stop(stop, tokenizer) -> list[list[int]] | None:
    """把 stop 参数编码成停止 token 序列（按完整序列匹配，不是单词匹配）。"""
    if not stop:
        return None
    texts = [stop] if isinstance(stop, str) else list(stop)
    sequences = [
        ids for text in texts if text and (ids := tokenizer.encode(text, add_special_tokens=False))
    ]
    return sequences or None


@router.post("/v1/completions", response_model=CompletionResponse)
async def completions(request: CompletionRequest):
    """文本补全（支持单条 / 批量 / 流式）。"""
    service = get_inference_service()
    model_name = app_state.model_name
    prompts = [request.prompt] if isinstance(request.prompt, str) else request.prompt
    stop = _encode_stop(request.stop, app_state.tokenizer)

    if request.stream:
        if len(prompts) > 1:
            raise HTTPException(400, "stream 模式不支持批量 prompt")
        return EventSourceResponse(
            _sse_completion(service, request, prompts[0], stop or [], model_name)
        )

    if len(prompts) > 1:
        results = service.generate_batch(
            prompts=prompts,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
            stop_sequences=stop,
        )
        choices = [
            CompletionResponseChoice(
                index=i,
                text=(prompts[i] if request.echo else "") + r["generated_text"],
                finish_reason=_finish_reason(r["finish_reason"]),
            )
            for i, r in enumerate(results)
        ]
        return CompletionResponse(
            id=results[0]["request_id"],
            created=_now(),
            model=model_name,
            choices=choices,
            usage=_usage(
                sum(r["num_prompt_tokens"] for r in results),
                sum(r["num_generated_tokens"] for r in results),
            ),
        )

    result = service.generate(
        prompt=prompts[0],
        max_tokens=request.max_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
        top_k=request.top_k,
        stop_sequences=stop,
    )
    return CompletionResponse(
        id=result["request_id"],
        created=_now(),
        model=model_name,
        choices=[
            CompletionResponseChoice(
                index=0,
                text=(prompts[0] if request.echo else "") + result["generated_text"],
                finish_reason=_finish_reason(result["finish_reason"]),
            )
        ],
        usage=_usage(result["num_prompt_tokens"], result["num_generated_tokens"]),
    )


async def _sse_completion(service, request, prompt, stop, model_name):
    """SSE 生成器：逐 chunk 推 `data: {...}`，最后一行 `data: [DONE]`。"""
    request_id = f"cmpl-{int(time.time() * 1000)}"
    created = _now()

    def event(text: str, finish_reason: str | None):
        chunk = CompletionStreamResponse(
            id=request_id,
            created=created,
            model=model_name,
            choices=[CompletionResponseChoice(index=0, text=text, finish_reason=finish_reason)],
        )
        return {"data": chunk.model_dump_json()}

    echo_pending = request.echo
    for chunk in service.generate_stream(
        prompt=prompt,
        max_tokens=request.max_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
        top_k=request.top_k,
        stop_sequences=stop or None,
    ):
        if chunk["finish_reason"] is None:
            text = chunk["token_text"]
            if echo_pending:
                text = prompt + text
                echo_pending = False
            yield event(text, None)
        else:
            yield event("", _finish_reason(chunk["finish_reason"]))

    yield {"data": "[DONE]"}


@router.get("/v1/models", response_model=ModelList)
async def list_models():
    return ModelList(data=[ModelCard(id=app_state.model_name, created=_now())])


@router.get("/v1/models/{model_id}", response_model=ModelCard)
async def get_model(model_id: str):
    if model_id != app_state.model_name:
        raise HTTPException(404, f"Model {model_id} not found")
    return ModelCard(id=app_state.model_name, created=_now())


@router.get("/health", response_model=HealthResponse)
async def health_check():
    service = app_state.inference_service
    if service is None:
        return HealthResponse(status="unhealthy")
    info = service.health()
    return HealthResponse(status=info["status"], model=app_state.model_name, device=info["device"])


@router.get("/stats", response_model=StatsResponse)
async def get_stats():
    stats = get_inference_service().get_stats()
    return StatsResponse(engine=stats["engine"], service=stats["service"])


@router.post("/stats/reset")
async def reset_stats():
    get_inference_service().reset_stats()
    return {"message": "Stats reset successfully"}
