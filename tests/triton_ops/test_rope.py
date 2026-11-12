"""triton_ops.apply_rope 的正确性测试

重点验证 **旋转语义**：必须与 layers.apply_rotary_pos_emb 的 rotate_half
（前后半段配对）一致，而不是相邻元素配对。两者在数值上完全不同。
"""

import pytest
import torch

from minivllm.layers.rotary_embedding import apply_rotary_pos_emb
from minivllm.triton_ops import apply_rope

from ._helpers import assert_close

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")

DTYPES = [torch.float32, torch.float16]
HEAD_DIM = 128
NUM_HEADS = 8


def make_cos_sin(max_position: int, head_dim: int, dtype=torch.float32):
    """构造 [max_position, head_dim] 的 cos/sin 表（后半段与前半段取值相同）"""
    torch.manual_seed(0)
    half = head_dim // 2
    freqs = torch.randn(max_position, half, device="cuda") / 8
    cos_half = torch.cos(freqs)
    sin_half = torch.sin(freqs)
    cos = torch.cat([cos_half, cos_half], dim=-1).to(dtype)
    sin = torch.cat([sin_half, sin_half], dim=-1).to(dtype)
    return cos, sin


def layers_reference(q, k, cos, sin, position_ids):
    """
    用 layers.apply_rotary_pos_emb 计算参考结果（q/k: [T, H, D]）

    cos/sin 先转成 q 的 dtype —— 这模拟真实模型的行为
    （``RotaryEmbedding.forward`` 返回的 cos/sin 已是 x.dtype）。
    若不转，fp32 的表会让 apply_rotary_pos_emb 因类型提升返回 fp32，
    与 kernel 的输出没法按同精度比较。
    """
    # 转成 apply_rotary_pos_emb 期望的 [batch, heads, seq, dim]
    q_4d = q.transpose(0, 1).unsqueeze(0)
    k_4d = k.transpose(0, 1).unsqueeze(0)

    cos_gathered = cos[position_ids].to(q.dtype).unsqueeze(0)  # [1, T, D]
    sin_gathered = sin[position_ids].to(q.dtype).unsqueeze(0)

    q_out, k_out = apply_rotary_pos_emb(q_4d, k_4d, cos_gathered, sin_gathered, unsqueeze_dim=1)
    return q_out.squeeze(0).transpose(0, 1), k_out.squeeze(0).transpose(0, 1)


@pytest.mark.parametrize("dtype", DTYPES)
def test_matches_layers_reference(dtype):
    """与 layers.apply_rotary_pos_emb 一致（rotate_half 语义）"""
    num_tokens = 32
    cos, sin = make_cos_sin(64, HEAD_DIM)
    position_ids = torch.arange(num_tokens, device="cuda")

    q = torch.randn(num_tokens, NUM_HEADS, HEAD_DIM, device="cuda", dtype=dtype)
    k = torch.randn(num_tokens, NUM_HEADS, HEAD_DIM, device="cuda", dtype=dtype)

    expected_q, expected_k = layers_reference(q, k, cos, sin, position_ids)
    actual_q, actual_k = apply_rope(q.clone(), k.clone(), cos, sin, position_ids)

    assert_close(actual_q, expected_q, f"q 不匹配 (dtype={dtype})")
    assert_close(actual_k, expected_k, f"k 不匹配 (dtype={dtype})")


def test_semantics_is_rotate_half_not_interleaved():
    """
    锁定语义：必须是前后半段配对，而不是相邻元素配对。

    如果哪天 kernel 被改成 x[::2]/x[1::2] 的写法，这个测试会失败。
    """
    num_tokens = 8
    cos, sin = make_cos_sin(16, HEAD_DIM)
    position_ids = torch.arange(num_tokens, device="cuda")

    q = torch.randn(num_tokens, NUM_HEADS, HEAD_DIM, device="cuda", dtype=torch.float32)
    k = torch.randn_like(q)

    actual_q, _ = apply_rope(q.clone(), k.clone(), cos, sin, position_ids)

    # 相邻元素配对（交错）语义的参考实现
    c = cos[position_ids].unsqueeze(1)
    s = sin[position_ids].unsqueeze(1)
    x_even = q[..., 0::2]
    x_odd = q[..., 1::2]
    c_paired = c[..., 0::2]
    s_paired = s[..., 0::2]
    interleaved = torch.stack(
        [x_even * c_paired - x_odd * s_paired, x_even * s_paired + x_odd * c_paired], dim=-1
    ).flatten(-2)

    assert not torch.allclose(actual_q, interleaved, rtol=1e-2, atol=1e-2), (
        "结果与交错语义一致，说明旋转语义被改错了"
    )


def test_position_ids_are_gathered():
    """非连续 position_ids 必须按位置正确取值"""
    num_tokens = 6
    cos, sin = make_cos_sin(128, HEAD_DIM)
    # 乱序且跳号的位置
    position_ids = torch.tensor([0, 5, 100, 3, 127, 42], device="cuda")

    q = torch.randn(num_tokens, NUM_HEADS, HEAD_DIM, device="cuda", dtype=torch.float32)
    k = torch.randn_like(q)

    expected_q, expected_k = layers_reference(q, k, cos, sin, position_ids)
    actual_q, actual_k = apply_rope(q.clone(), k.clone(), cos, sin, position_ids)

    assert_close(actual_q, expected_q, "乱序 position_ids 的 q")
    assert_close(actual_k, expected_k, "乱序 position_ids 的 k")


def test_only_first_half_of_table_is_read():
    """
    cos/sin 表只有前 d/2 列会被读取。

    后半段与前半段取值相同只是 HF 的构造方式；kernel 依赖的是 rotate_half
    公式，不应受后半段内容影响。
    """
    num_tokens = 16
    cos, sin = make_cos_sin(32, HEAD_DIM)
    position_ids = torch.arange(num_tokens, device="cuda")

    q = torch.randn(num_tokens, NUM_HEADS, HEAD_DIM, device="cuda", dtype=torch.float32)
    k = torch.randn_like(q)

    baseline_q, _ = apply_rope(q.clone(), k.clone(), cos, sin, position_ids)

    # 把后半段换成垃圾值，结果应完全不变
    cos_garbage = cos.clone()
    sin_garbage = sin.clone()
    cos_garbage[:, HEAD_DIM // 2 :] = 999.0
    sin_garbage[:, HEAD_DIM // 2 :] = -999.0

    actual_q, _ = apply_rope(q.clone(), k.clone(), cos_garbage, sin_garbage, position_ids)

    torch.testing.assert_close(actual_q, baseline_q, rtol=0, atol=0)


def test_strided_q_and_k():
    """q/k 来自同一块 qkv 缓冲的切片时是非连续的，stride 必须被正确处理"""
    num_tokens = 12
    cos, sin = make_cos_sin(32, HEAD_DIM)
    position_ids = torch.arange(num_tokens, device="cuda")

    hidden = NUM_HEADS * HEAD_DIM
    qkv = torch.randn(num_tokens, 3 * hidden, device="cuda", dtype=torch.float32)
    q, k, _ = qkv.split(hidden, dim=-1)
    q = q.view(num_tokens, NUM_HEADS, HEAD_DIM)
    k = k.view(num_tokens, NUM_HEADS, HEAD_DIM)

    assert not q.is_contiguous(), "构造的切片本应是非连续的，测试前提不成立"

    expected_q = q.clone()
    expected_k = k.clone()
    apply_rope(expected_q, expected_k, cos, sin, position_ids)

    actual = qkv.clone()
    aq, ak, _ = actual.split(hidden, dim=-1)
    apply_rope(
        aq.view(num_tokens, NUM_HEADS, HEAD_DIM),
        ak.view(num_tokens, NUM_HEADS, HEAD_DIM),
        cos,
        sin,
        position_ids,
    )

    assert_close(actual[:, :hidden].view(num_tokens, NUM_HEADS, HEAD_DIM), expected_q, "非连续 q")
    assert_close(
        actual[:, hidden : 2 * hidden].view(num_tokens, NUM_HEADS, HEAD_DIM),
        expected_k,
        "非连续 k",
    )
    # v 分支不应被触碰
    torch.testing.assert_close(actual[:, 2 * hidden :], qkv[:, 2 * hidden :], rtol=0, atol=0)


def test_4d_layout_matches_transposed_3d():
    """
    4 维 [batch, heads, seq, dim] 布局（传统 KV cache 路径）与把同一批数据
    转成 [tokens, heads, dim] 后计算的结果必须一致。
    """
    num_batch, num_seq = 2, 10
    cos, sin = make_cos_sin(32, HEAD_DIM)
    position_ids = torch.arange(num_seq, device="cuda").expand(num_batch, -1)

    # [batch, heads, seq, dim]
    q4 = torch.randn(num_batch, NUM_HEADS, num_seq, HEAD_DIM, device="cuda")
    k4 = torch.randn_like(q4)

    # 同一批数据的 [batch*seq, heads, dim] 视图
    q3 = q4.transpose(1, 2).reshape(num_batch * num_seq, NUM_HEADS, HEAD_DIM).clone()
    k3 = k4.transpose(1, 2).reshape(num_batch * num_seq, NUM_HEADS, HEAD_DIM).clone()
    pos3 = position_ids.reshape(-1)

    expected_q, expected_k = apply_rope(q3, k3, cos, sin, pos3)

    actual_q = q4.clone()
    actual_k = k4.clone()
    # expand 出来的 position_ids 在 batch 维 stride 为 0，kernel 必须支持
    apply_rope(actual_q, actual_k, cos, sin, position_ids)

    assert_close(
        actual_q.transpose(1, 2).reshape(num_batch * num_seq, NUM_HEADS, HEAD_DIM),
        expected_q,
        "4 维布局的 q",
    )
    assert_close(
        actual_k.transpose(1, 2).reshape(num_batch * num_seq, NUM_HEADS, HEAD_DIM),
        expected_k,
        "4 维布局的 k",
    )


def test_4d_layout_batch_isolation():
    """不同 batch 必须按各自的 position_ids 取值，不能串"""
    num_batch, num_seq = 3, 4
    cos, sin = make_cos_sin(64, HEAD_DIM)
    # 每个 batch 用不同的位置
    position_ids = torch.tensor([[0, 1, 2, 3], [10, 11, 12, 13], [40, 41, 42, 43]], device="cuda")

    q = torch.randn(num_batch, NUM_HEADS, num_seq, HEAD_DIM, device="cuda")
    k = torch.randn_like(q)

    actual_q, _ = apply_rope(q.clone(), k.clone(), cos, sin, position_ids)
    expected_q, _ = layers_reference(
        q.transpose(1, 2).reshape(num_batch * num_seq, NUM_HEADS, HEAD_DIM),
        k.transpose(1, 2).reshape(num_batch * num_seq, NUM_HEADS, HEAD_DIM),
        cos,
        sin,
        position_ids.reshape(-1),
    )

    assert_close(
        actual_q.transpose(1, 2).reshape(num_batch * num_seq, NUM_HEADS, HEAD_DIM),
        expected_q,
        "跨 batch 位置串扰",
    )


def test_in_place_modification():
    """apply_rope 原地修改并返回同一批张量"""
    cos, sin = make_cos_sin(16, HEAD_DIM)
    position_ids = torch.arange(4, device="cuda")
    q = torch.randn(4, NUM_HEADS, HEAD_DIM, device="cuda", dtype=torch.float32)
    k = torch.randn_like(q)

    original_q = q.clone()
    out_q, out_k = apply_rope(q, k, cos, sin, position_ids)

    assert out_q is q and out_k is k
    assert not torch.allclose(q, original_q), "应当原地修改了 q"


def test_odd_head_dim_raises():
    """head_dim 为奇数时报错"""
    cos, sin = make_cos_sin(16, HEAD_DIM)
    q = torch.randn(4, NUM_HEADS, 127, device="cuda")
    k = torch.randn(4, NUM_HEADS, 127, device="cuda")

    with pytest.raises(ValueError, match="偶数"):
        apply_rope(q, k, cos, sin, torch.arange(4, device="cuda"))


def test_head_dim_mismatch_raises():
    """表宽度与 head_dim 不一致时报错"""
    cos, sin = make_cos_sin(16, 64)
    q = torch.randn(4, NUM_HEADS, HEAD_DIM, device="cuda")
    k = torch.randn(4, NUM_HEADS, HEAD_DIM, device="cuda")

    with pytest.raises(ValueError, match="不匹配"):
        apply_rope(q, k, cos, sin, torch.arange(4, device="cuda"))


def test_position_out_of_range_raises():
    """位置超出表范围时报错，而不是静默读到越界内存"""
    cos, sin = make_cos_sin(16, HEAD_DIM)
    q = torch.randn(4, NUM_HEADS, HEAD_DIM, device="cuda")
    k = torch.randn_like(q)
    position_ids = torch.tensor([0, 1, 2, 16], device="cuda")  # 16 越界

    with pytest.raises(ValueError, match="超出"):
        apply_rope(q, k, cos, sin, position_ids)


def test_qk_head_count_mismatch_raises():
    """q 与 k 的 head 数不一致时报错"""
    cos, sin = make_cos_sin(16, HEAD_DIM)
    q = torch.randn(4, NUM_HEADS, HEAD_DIM, device="cuda")
    k = torch.randn(4, NUM_HEADS // 2, HEAD_DIM, device="cuda")

    with pytest.raises(ValueError):
        apply_rope(q, k, cos, sin, torch.arange(4, device="cuda"))
