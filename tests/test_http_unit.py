"""
服务器模块单元测试

测试服务器组件的导入和基本功能，不需要启动服务器
"""

import pytest


class TestServerImports:
    """测试服务器模块导入"""

    def test_import_app(self):
        """测试导入 app 模块"""
        from minillm.server import create_app

        assert create_app is not None

    def test_import_dependencies(self):
        """测试导入依赖模块"""
        from minillm.server.dependencies import (
            AppState,
            app_state,
            get_inference_service,
            get_model_manager,
        )

        assert AppState is not None
        assert app_state is not None
        assert get_inference_service is not None
        assert get_model_manager is not None

    def test_import_routes(self):
        """测试导入路由模块"""
        from minillm.server.routes import router

        assert router is not None

    def test_import_schemas(self):
        """测试导入 schemas 模块"""
        from minillm.server.schemas import (
            ChatCompletionRequest,
            ChatCompletionResponse,
            CompletionRequest,
            CompletionResponse,
        )

        assert ChatCompletionRequest is not None
        assert ChatCompletionResponse is not None
        assert CompletionRequest is not None
        assert CompletionResponse is not None


class TestServerSchemas:
    """测试 Pydantic schemas"""

    def test_chat_completion_request(self):
        """测试 ChatCompletionRequest schema"""
        from minillm.server.schemas import ChatCompletionRequest, ChatMessage

        request = ChatCompletionRequest(
            model="test",
            messages=[
                ChatMessage(role="user", content="Hello"),
            ],
        )

        assert request.model == "test"
        assert len(request.messages) == 1
        assert request.messages[0].role == "user"
        assert request.messages[0].content == "Hello"
        assert request.max_tokens == 128  # 默认值

    def test_chat_completion_request_validation(self):
        """测试 ChatCompletionRequest 参数验证"""
        from minillm.server.schemas import ChatCompletionRequest, ChatMessage

        # 无效的 temperature
        with pytest.raises(ValueError):
            ChatCompletionRequest(
                model="test",
                messages=[ChatMessage(role="user", content="Hi")],
                temperature=-1,
            )

        # 无效的 top_p
        with pytest.raises(ValueError):
            ChatCompletionRequest(
                model="test",
                messages=[ChatMessage(role="user", content="Hi")],
                top_p=1.5,
            )

        # 无效的 max_tokens
        with pytest.raises(ValueError):
            ChatCompletionRequest(
                model="test",
                messages=[ChatMessage(role="user", content="Hi")],
                max_tokens=0,
            )

    def test_completion_request(self):
        """测试 CompletionRequest schema"""
        from minillm.server.schemas import CompletionRequest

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
        from minillm.server.schemas import CompletionRequest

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
        from minillm.server.routes import _encode_stop_sequences

        assert _encode_stop_sequences(None, _FakeTokenizer()) is None

    def test_single_string(self):
        from minillm.server.routes import _encode_stop_sequences

        assert _encode_stop_sequences("ab", _FakeTokenizer()) == [[ord("a"), ord("b")]]

    def test_list_keeps_every_entry(self):
        """stop 数组中的每一项都要生效，不能只取第一个"""
        from minillm.server.routes import _encode_stop_sequences

        result = _encode_stop_sequences(["a", "bc"], _FakeTokenizer())

        assert result == [[ord("a")], [ord("b"), ord("c")]]

    def test_empty_strings_are_dropped(self):
        from minillm.server.routes import _encode_stop_sequences

        assert _encode_stop_sequences(["", "a"], _FakeTokenizer()) == [[ord("a")]]
        assert _encode_stop_sequences("", _FakeTokenizer()) is None

    def test_stop_uses_no_special_tokens(self):
        """停止字符串本身不该被特殊 token 修饰"""
        from minillm.server.routes import _encode_stop_sequences

        calls = []

        class RecordingTokenizer:
            def encode(self, text, add_special_tokens=True):
                calls.append(add_special_tokens)
                return [1]

        _encode_stop_sequences("stop", RecordingTokenizer())

        assert calls == [False]


class TestChatAPIDisabled:
    """chat 接口当前整体停用（见 routes.ENABLE_CHAT_API），确保不会被误用"""

    @staticmethod
    def _request(stream: bool = False):
        from minillm.server.schemas import ChatCompletionRequest, ChatMessage

        return ChatCompletionRequest(
            model="test",
            messages=[ChatMessage(role="user", content="Hello")],
            stream=stream,
        )

    def test_switch_is_off(self):
        """默认应处于停用状态，接口恢复时把开关改成 True 即可"""
        from minillm.server.routes import ENABLE_CHAT_API

        assert ENABLE_CHAT_API is False

    def test_handler_returns_501(self):
        """非流式与流式都应直接返回 501，而不是进入生成流程"""
        import asyncio

        from fastapi import HTTPException

        from minillm.server.routes import chat_completions

        for stream in (False, True):
            with pytest.raises(HTTPException) as excinfo:
                asyncio.run(chat_completions(self._request(stream=stream)))

            assert excinfo.value.status_code == 501
            assert "/v1/completions" in excinfo.value.detail


class TestAppState:
    """测试应用状态管理"""

    def test_app_state_initial(self):
        """测试初始应用状态"""
        from minillm.server.dependencies import AppState

        state = AppState()
        assert state.model_manager is None
        assert state.inference_service is None

    def test_get_model_manager_not_initialized(self):
        """测试未初始化时获取模型管理器"""
        from minillm.server.dependencies import app_state, get_model_manager

        # 保存原始状态
        original_manager = app_state.model_manager

        try:
            # 设置为未初始化状态
            app_state.model_manager = None

            with pytest.raises(RuntimeError, match="Model manager not initialized"):
                get_model_manager()
        finally:
            # 恢复原始状态
            app_state.model_manager = original_manager

    def test_get_inference_service_not_initialized(self):
        """测试未初始化时获取推理服务"""
        from minillm.server.dependencies import app_state, get_inference_service

        # 保存原始状态
        original_service = app_state.inference_service

        try:
            # 设置为未初始化状态
            app_state.inference_service = None

            with pytest.raises(RuntimeError, match="Inference service not initialized"):
                get_inference_service()
        finally:
            # 恢复原始状态
            app_state.inference_service = original_service


class TestCLI:
    """测试命令行工具"""

    def test_import_cli(self):
        """测试导入 CLI 模块"""
        from minillm.cli.serve import serve_command

        assert serve_command is not None

    def test_cli_main(self):
        """测试 CLI 入口"""
        from minillm.cli.main import main

        # 只测试导入是否成功
        assert main is not None
