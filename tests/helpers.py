"""测试用的高层辅助函数。

模型层现在只保留 `forward`；所有"从 prompt 生成一串 token"的用例统一走
`Engine`，这样测试覆盖的就是生产路径（Scheduler + ModelRunner + 采样），
而不是模型里另写一套循环。
"""

import torch

from minivllm.engine import Engine
from minivllm.models.base_model import BaseModel
from minivllm.scheduler import SchedulerConfig
from minivllm.sequence import GenerationRequest


def make_engine(
    model: BaseModel,
    *,
    max_num_seqs: int = 4,
    max_model_len: int = 2048,
    eos_token_id: int | None = None,
    device: str | None = None,
) -> Engine:
    """给一个已加载的模型套上 Engine（默认关闭 PagedAttention）。

    Args:
        model: 语言模型
        max_num_seqs: 批内序列上限
        max_model_len: 单请求最大长度
        eos_token_id: 命中即停止的 token
        device: 默认从模型参数推导
    """
    if device is None:
        param = next(model.parameters(), None)
        device = str(param.device) if param is not None else "cpu"

    config = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_model_len=max_model_len,
        eos_token_id=eos_token_id,
        enable_paged_attention=False,
    )
    return Engine(model, scheduler_config=config, device=device)


def generate_tokens(
    model: BaseModel,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    temperature: float = 0.0,
    top_k: int = -1,
    eos_token_id: int | None = None,
    device: str | None = None,
) -> list[int]:
    """用 Engine 从 `input_ids`（[1, seq_len]）生成，返回新 token 列表。

    与旧 `model.generate()` 的语义一致：EOS 会出现在结果末尾。
    """
    request = GenerationRequest(
        prompt="",
        prompt_token_ids=input_ids[0].detach().cpu().to(torch.long),
        max_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )
    engine = make_engine(model, eos_token_id=eos_token_id, device=device)
    sequence = engine.generate(request)
    return list(sequence.generated_token_ids)
