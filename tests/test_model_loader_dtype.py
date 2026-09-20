"""
模型加载 dtype 行为测试

覆盖三个曾经失效的点：
1. load_model(dtype=...) 曾把 dtype 吞进 **kwargs 传给构造函数，从未到达 loader
2. BaseModelLoader 曾计算出 dtype 却从未应用（模型始终是 fp32）
3. Module.to(dtype) 会把非持久 buffer 一起降精度，RoPE 的 inv_freq 必须保持 fp32
"""

import pytest
import torch

from minillm.layers.rotary_embedding import Qwen3_5TextRotaryEmbedding, RotaryEmbedding
from minillm.model_loader import load_model
from minillm.model_loader.default_loader import DefaultModelLoader
from minillm.utils.dtype_utils import resolve_dtype

# ============================================================================
# dtype 透传（不需要真实模型，用 monkeypatch 捕获参数）
# ============================================================================


class TestDtypeForwarding:
    """load_model 必须把 dtype 透传给 loader.load_model"""

    def _capture(self, monkeypatch):
        captured = {}

        def fake_load_model(self, model_path, device="cuda", dtype=None):
            captured["model_path"] = model_path
            captured["device"] = device
            captured["dtype"] = dtype
            return "sentinel"

        monkeypatch.setattr(DefaultModelLoader, "load_model", fake_load_model)
        return captured

    def test_explicit_dtype_is_forwarded(self, monkeypatch):
        """显式 dtype 必须原样传到 loader.load_model"""
        captured = self._capture(monkeypatch)

        result = load_model("dummy-path", device="cpu", dtype=torch.float32)

        assert result == "sentinel"
        assert captured["dtype"] is torch.float32
        assert captured["device"] == "cpu"
        assert captured["model_path"] == "dummy-path"

    def test_default_dtype_is_none(self, monkeypatch):
        """不传 dtype 时应传 None，交由 loader 回退到 config"""
        captured = self._capture(monkeypatch)

        load_model("dummy-path", device="cpu")

        assert captured["dtype"] is None


# ============================================================================
# dtype 真正生效（需要真实模型）
# ============================================================================


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestLoadedDtype:
    """验证加载后的模型 dtype 符合预期"""

    def test_explicit_dtype_is_applied(self, qwen35_model_path):
        """显式指定的 dtype 必须真正生效（回归：曾被静默忽略）"""
        model = load_model(qwen35_model_path, device="cuda", dtype=torch.float32)

        assert {p.dtype for p in model.parameters()} == {torch.float32}

        del model
        torch.cuda.empty_cache()

    def test_default_dtype_comes_from_config(self, qwen35_model):
        """dtype=None 时必须采用 config 声明的 torch_dtype"""
        expected = resolve_dtype(None, fallback_from=qwen35_model.config)

        assert expected == torch.float16, "此测试假定 Qwen3.5 的 config 声明 float16"
        assert {p.dtype for p in qwen35_model.parameters()} == {expected}

    def test_inv_freq_stays_float32(self, qwen35_model):
        """
        RoPE 的 inv_freq 必须保持 fp32

        它是非持久 buffer，会被 Module.to(dtype) 一起降精度；而 cos/sin 是在
        forward 中由它算出的，一旦降精度就不可逆。
        """
        assert {p.dtype for p in qwen35_model.parameters()} == {torch.float16}, (
            "此测试假定模型以 fp16 加载"
        )

        rotaries = [
            (name, module)
            for name, module in qwen35_model.named_modules()
            if isinstance(module, RotaryEmbedding | Qwen3_5TextRotaryEmbedding)
        ]
        assert rotaries, "未找到任何 RoPE 模块，测试无效"

        for name, rotary in rotaries:
            assert rotary.inv_freq.dtype == torch.float32, (
                f"{name}.inv_freq 被降精度为 {rotary.inv_freq.dtype}，RoPE 会丢精度"
            )
