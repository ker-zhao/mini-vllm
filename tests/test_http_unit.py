"""
服务器模块单元测试

测试服务器组件的导入和基本功能，不需要启动服务器
"""

import pytest


class TestServerImports:
    """测试服务器模块导入"""

    def test_import_app(self):
        """测试导入 app 模块"""
        from minivllm.server import create_app

        assert create_app is not None

    def test_import_state(self):
        """测试导入进程级状态模块"""
        from minivllm.server.state import AppState, app_state, get_inference_service

        assert AppState is not None
        assert app_state is not None
        assert get_inference_service is not None

    def test_import_routes(self):
        """测试导入路由模块"""
        from minivllm.server.routes import router

        assert router is not None

    def test_import_schemas(self):
        """测试导入 schemas 模块"""
        from minivllm.server.schemas import (
            CompletionRequest,
            CompletionResponse,
        )

        assert CompletionRequest is not None
        assert CompletionResponse is not None


class TestServerSchemas:
    """测试 Pydantic schemas"""

    def test_completion_request(self):
        """测试 CompletionRequest schema"""
        from minivllm.server.schemas import CompletionRequest

        request = CompletionRequest(
            model="test",
            prompt="Hello",
            max_tokens=100,
        )

        assert request.model == "test"
        assert request.prompt == "Hello"
        assert request.max_tokens == 100

    def test_completion_request_batch(self):
        """测试批量 CompletionRequest"""
        from minivllm.server.schemas import CompletionRequest

        request = CompletionRequest(
            model="test",
            prompt=["Hello", "Hi", "Hey"],
            max_tokens=50,
        )

        assert isinstance(request.prompt, list)
        assert len(request.prompt) == 3


class _FakeTokenizer:
    """把每个字符当作一个 token 的极简 tokenizer"""

    def encode(self, text, add_special_tokens=True):
        return [ord(ch) for ch in text]


class TestStopSequenceEncoding:
    """测试 stop 参数到停止 token 序列的转换"""

    def test_none_returns_none(self):
        from minivllm.server.routes import _encode_stop

        assert _encode_stop(None, _FakeTokenizer()) is None

    def test_single_string(self):
        from minivllm.server.routes import _encode_stop

        assert _encode_stop("ab", _FakeTokenizer()) == [[ord("a"), ord("b")]]

    def test_list_keeps_every_entry(self):
        """stop 数组中的每一项都要生效，不能只取第一个"""
        from minivllm.server.routes import _encode_stop

        result = _encode_stop(["a", "bc"], _FakeTokenizer())

        assert result == [[ord("a")], [ord("b"), ord("c")]]

    def test_empty_strings_are_dropped(self):
        from minivllm.server.routes import _encode_stop

        assert _encode_stop(["", "a"], _FakeTokenizer()) == [[ord("a")]]
        assert _encode_stop("", _FakeTokenizer()) is None

    def test_stop_uses_no_special_tokens(self):
        """停止字符串本身不该被特殊 token 修饰"""
        from minivllm.server.routes import _encode_stop

        calls = []

        class RecordingTokenizer:
            def encode(self, text, add_special_tokens=True):
                calls.append(add_special_tokens)
                return [1]

        _encode_stop("stop", RecordingTokenizer())

        assert calls == [False]


class TestAppState:
    """测试应用状态管理"""

    def test_app_state_initial(self):
        """AppState 默认是个干净的容器"""
        from minivllm.server.state import AppState

        state = AppState()
        assert state.inference_service is None
        assert state.tokenizer is None

    def test_get_inference_service_not_initialized(self):
        """未初始化时取服务应报错，而不是返回 None"""
        from minivllm.server.state import app_state, get_inference_service

        original = app_state.inference_service
        try:
            app_state.inference_service = None
            with pytest.raises(RuntimeError, match="尚未初始化"):
                get_inference_service()
        finally:
            app_state.inference_service = original


class TestCLI:
    """测试命令行工具"""

    def test_import_cli(self):
        """测试导入 CLI 模块"""
        from minivllm.cli import serve_command

        assert serve_command is not None

    def test_cli_main(self):
        """测试 CLI 入口"""
        from minivllm.cli import main

        # 只测试导入是否成功
        assert main is not None
