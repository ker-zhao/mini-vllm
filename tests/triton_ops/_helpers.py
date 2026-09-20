"""triton_ops 测试的共享工具"""

import torch

# fp16 下 Triton kernel 与 torch 参考实现的差异来自运算顺序（fp32 中间结果 vs
# 中途转 fp16），量级在 1~2 个 ulp。以 logits / hidden 的典型量级 ~10 计，
# 绝对值约 1e-2 以内；相对容差 5e-3 足以覆盖且仍能捕获真实错误（真实错误
# 的相对偏差是 1e-1 以上量级）。
FP16_RTOL = 5e-3
FP16_ATOL = 1e-3

FP32_RTOL = 1e-5
FP32_ATOL = 1e-6


def tolerances(dtype: torch.dtype) -> tuple[float, float]:
    """按 dtype 返回 (rtol, atol)"""
    if dtype == torch.float32:
        return FP32_RTOL, FP32_ATOL
    return FP16_RTOL, FP16_ATOL


def assert_close(actual: torch.Tensor, expected: torch.Tensor, msg: str = ""):
    """按 dtype 自动选择容差比较（比较前统一升到 fp32）"""
    rtol, atol = tolerances(expected.dtype)
    torch.testing.assert_close(
        actual.float(),
        expected.float(),
        rtol=rtol,
        atol=atol,
        msg=lambda m: f"{msg}\n{m}" if msg else m,
    )
