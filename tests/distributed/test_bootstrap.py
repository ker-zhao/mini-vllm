"""张量并行自举与两个服务入口的配置解析。

这里全部是单进程测试：自举只负责**拼出** torchrun 命令行，真正的多进程拉起
交给 tests/test_tp_control_flow.py（需要 GPU）。本文件守住的核心是——
「自举出来的子进程命令，必须能让子进程还原出当前这份配置」。

回归背景：env 入口（``python -m minivllm.server``）曾把子进程入口硬编码成
``minivllm.cli serve``，而它自己不传任何 CLI 参数，于是子进程报
``error: the following arguments are required: --model`` 直接退出。
"""

import argparse
import os
import subprocess
from collections.abc import Iterator, Sequence

import pytest

from minivllm.cli import build_parser, extract_subcommand_argv
from minivllm.distributed.bootstrap import build_torchrun_command, maybe_reexec_as_torchrun
from minivllm.launcher import ServeConfig, main_from_env

# build_torchrun_command 的前 3 项固定是解释器与 torchrun 本身，其后才是 torchrun 的选项
_TORCHRUN_ARGV_START = 3


@pytest.fixture(autouse=True)
def _clear_pet_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """torchrun 的 ``-m/--module`` 等开关会回落到 ``PET_*`` 环境变量，清掉以求确定性"""
    for name in list(os.environ):
        if name.startswith("PET_"):
            monkeypatch.delenv(name)
    yield


def parse_as_torchrun(cmd: Sequence[str]) -> argparse.Namespace:
    """把构造出的命令按 torchrun 自己的解析器拆开，验证它确实能被执行"""
    from torch.distributed.run import parse_args

    return parse_args(list(cmd[_TORCHRUN_ARGV_START:]))


def entry_argv(cmd: Sequence[str]) -> list[str]:
    """子进程最终执行的入口 argv（``-m`` 模块名 + 其参数）

    从 torchrun 的解析结果派生，避免把 torchrun 选项个数写死在断言里。
    """
    args = parse_as_torchrun(cmd)
    return ["-m", args.training_script, *args.training_script_args]


class TestBuildTorchrunCommand:
    def test_cli_entry_forwards_original_argv(self):
        """CLI 入口：子进程必须拿到 serve 及其后的全部原始参数"""
        cmd = build_torchrun_command(
            2, "minivllm.cli", ["serve", "--model", "/m", "--tp-size", "2"]
        )

        args = parse_as_torchrun(cmd)
        assert args.module is True
        assert args.training_script == "minivllm.cli"
        assert args.training_script_args == ["serve", "--model", "/m", "--tp-size", "2"]

        # 子进程的 argv 必须能被 CLI 自己的解析器接受，且模型路径没丢
        parsed = build_parser().parse_args(args.training_script_args)
        assert parsed.command == "serve"
        assert parsed.model_path == "/m"
        assert parsed.tensor_parallel_size == 2

    def test_env_entry_targets_server_module(self):
        """env 入口：重启自己，配置靠继承的环境变量传递，因此不带任何参数"""
        cmd = build_torchrun_command(2, "minivllm.server", [])

        args = parse_as_torchrun(cmd)
        assert args.module is True
        assert args.training_script == "minivllm.server"
        assert args.training_script_args == []
        assert cmd[-2:] == ["-m", "minivllm.server"]

    def test_bare_serve_is_rejected_by_cli_parser(self):
        """反证：零参数的 CLI 入口无法启动 —— 这正是本次 bug 的形态"""
        with pytest.raises(SystemExit):
            build_parser().parse_args(["serve"])


class TestMaybeReexecAsTorchrun:
    @staticmethod
    def _spy(monkeypatch: pytest.MonkeyPatch, returncode: int = 0) -> dict:
        """拦下 subprocess.run，记录命令与子进程环境"""
        captured: dict = {}

        def fake_run(cmd, env=None, **kwargs):
            captured["cmd"] = cmd
            captured["env"] = env
            return subprocess.CompletedProcess(cmd, returncode)

        monkeypatch.setattr("minivllm.distributed.bootstrap.subprocess.run", fake_run)
        return captured

    def test_skips_without_tp(self, monkeypatch: pytest.MonkeyPatch):
        captured = self._spy(monkeypatch)

        code = maybe_reexec_as_torchrun(1, "gloo", entry_module="minivllm.server", entry_args=[])

        assert code is None
        assert captured == {}

    def test_skips_inside_torchrun(self, monkeypatch: pytest.MonkeyPatch):
        """已在 torchrun 下不得再自举，否则无限递归"""
        for var in ("WORLD_SIZE", "RANK"):
            monkeypatch.setenv(var, "2")
        captured = self._spy(monkeypatch)

        code = maybe_reexec_as_torchrun(2, "gloo", entry_module="minivllm.server", entry_args=[])

        assert code is None
        assert captured == {}

    def test_spawns_with_env_and_transparent_exit_code(self, monkeypatch: pytest.MonkeyPatch):
        for var in ("WORLD_SIZE", "RANK"):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("MINIVLLM_TP_SIZE", "2")
        captured = self._spy(monkeypatch, returncode=7)

        code = maybe_reexec_as_torchrun(
            2,
            "gloo",
            entry_module="minivllm.cli",
            entry_args=["serve", "--model", "/m"],
        )

        assert code == 7  # 子进程退出码原样透传
        assert entry_argv(captured["cmd"]) == [
            "-m",
            "minivllm.cli",
            "serve",
            "--model",
            "/m",
        ]
        # 子进程要拿到后端选择，以及非 driver 里沿用 OMP_NUM_THREADS=1 的约定
        assert captured["env"]["MINIVLLM_TP_BACKEND"] == "gloo"
        assert captured["env"]["OMP_NUM_THREADS"] == "1"
        # 其余环境变量（含 MINIVLLM_* 配置）整体继承
        assert captured["env"]["MINIVLLM_TP_SIZE"] == "2"
        assert "PATH" in captured["env"]


class TestServeConfigFromEnv:
    def test_defaults(self):
        config = ServeConfig.from_env({"MINIVLLM_MODEL_PATH": "/m"})

        assert config.model_path == "/m"
        assert (config.host, config.port) == ("0.0.0.0", 8000)
        assert config.device == "cuda"
        assert config.max_concurrent == 8
        assert (config.max_model_len, config.max_num_batched_tokens) == (2048, 2048)
        assert config.scheduling_policy == "fcfs"
        assert config.disable_cors is False
        assert (config.tensor_parallel_size, config.tp_backend) == (1, "auto")
        assert config.reload is False  # reload 只属于 CLI

    def test_overrides(self):
        config = ServeConfig.from_env(
            {
                "MINIVLLM_MODEL_PATH": "/m",
                "MINIVLLM_HOST": "127.0.0.1",
                "MINIVLLM_PORT": "9000",
                "MINIVLLM_DEVICE": "cuda:1",
                "MINIVLLM_MAX_CONCURRENT": "2",
                "MINIVLLM_MAX_MODEL_LEN": "512",
                "MINIVLLM_MAX_BATCH_TOKENS": "1024",
                "MINIVLLM_SCHEDULING_POLICY": "priority",
                "MINIVLLM_DISABLE_CORS": "1",
                "MINIVLLM_TP_SIZE": "2",
                "MINIVLLM_TP_BACKEND": "gloo",
            }
        )

        assert config.host == "127.0.0.1"
        assert config.port == 9000
        assert config.device == "cuda:1"
        assert config.max_concurrent == 2
        assert config.max_model_len == 512
        assert config.max_num_batched_tokens == 1024
        assert config.scheduling_policy == "priority"
        assert config.disable_cors is True
        assert (config.tensor_parallel_size, config.tp_backend) == (2, "gloo")

    @pytest.mark.parametrize("raw", ["1", "true", "YES", "On"])
    def test_disable_cors_truthy(self, raw: str):
        config = ServeConfig.from_env({"MINIVLLM_MODEL_PATH": "/m", "MINIVLLM_DISABLE_CORS": raw})
        assert config.disable_cors is True

    @pytest.mark.parametrize("raw", ["0", "false", "No", "OFF", ""])
    def test_disable_cors_falsy(self, raw: str):
        config = ServeConfig.from_env({"MINIVLLM_MODEL_PATH": "/m", "MINIVLLM_DISABLE_CORS": raw})
        assert config.disable_cors is False

    @pytest.mark.parametrize(
        "env", [{}, {"MINIVLLM_MODEL_PATH": ""}, {"MINIVLLM_MODEL_PATH": "  "}]
    )
    def test_missing_model_path(self, env: dict):
        with pytest.raises(ValueError, match="MINIVLLM_MODEL_PATH"):
            ServeConfig.from_env(env)

    @pytest.mark.parametrize(
        "env",
        [
            {"MINIVLLM_MODEL_PATH": "/m", "MINIVLLM_PORT": "八千"},
            {"MINIVLLM_MODEL_PATH": "/m", "MINIVLLM_TP_SIZE": "许多"},
            {"MINIVLLM_MODEL_PATH": "/m", "MINIVLLM_DISABLE_CORS": "maybe"},
            {"MINIVLLM_MODEL_PATH": "/m", "MINIVLLM_SCHEDULING_POLICY": "random"},
            {"MINIVLLM_MODEL_PATH": "/m", "MINIVLLM_TP_BACKEND": "mpi"},
        ],
    )
    def test_invalid_values_name_the_variable(self, env: dict):
        """报错必须点名是哪个变量，否则 .env.local 写错时无从下手"""
        with pytest.raises(ValueError) as excinfo:
            ServeConfig.from_env(env)

        assert any(name in str(excinfo.value) for name in env if name != "MINIVLLM_MODEL_PATH")


class TestServeConfigFromCliArgs:
    def test_maps_parser_output(self):
        args = build_parser().parse_args(
            [
                "serve",
                "--model",
                "/m",
                "--max-batch-tokens",
                "1024",
                "--disable-cors",
                "--scheduling-policy",
                "priority",
                "--tp-size",
                "2",
            ]
        )

        config = ServeConfig.from_cli_args(args)

        assert config.model_path == "/m"
        assert config.max_num_batched_tokens == 1024
        assert config.disable_cors is True
        assert config.scheduling_policy == "priority"
        assert config.tensor_parallel_size == 2
        assert config.reload is False

    def test_tolerates_partial_namespace(self):
        """手工构造的残缺 Namespace 也能构造配置，缺字段走默认值"""
        config = ServeConfig.from_cli_args(argparse.Namespace(model_path="/m"))

        assert config.model_path == "/m"
        assert config.port == 8000
        assert config.disable_cors is False


class TestExtractSubcommandArgv:
    def test_without_global_flags(self):
        argv = ["serve", "--model", "/m"]
        assert extract_subcommand_argv(argv, "serve") == ["--model", "/m"]

    def test_with_global_flag_before_subcommand(self):
        """``mini-vllm -v serve ...`` 时子命令不在 argv[1]，不能按固定下标切"""
        argv = ["-v", "serve", "--model", "/m", "--tp-size", "2"]
        assert extract_subcommand_argv(argv, "serve") == ["--model", "/m", "--tp-size", "2"]

    def test_value_that_looks_like_subcommand(self):
        argv = ["serve", "--model", "serve"]
        assert extract_subcommand_argv(argv, "serve") == ["--model", "serve"]

    def test_missing_subcommand(self):
        assert extract_subcommand_argv(["-v"], "serve") == []


class TestEnvEntryPoint:
    def test_reexecs_as_server_module(self, monkeypatch: pytest.MonkeyPatch):
        """端到端复现用户场景：env 入口 + TP=2 时的自举命令

        修好前这里会是零参数的 ``-m minivllm.cli serve``，子进程 argparse 报错。
        """
        for var in ("WORLD_SIZE", "RANK"):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("MINIVLLM_MODEL_PATH", "/m")
        monkeypatch.setenv("MINIVLLM_TP_SIZE", "2")
        monkeypatch.setenv("MINIVLLM_TP_BACKEND", "gloo")

        captured: dict = {}

        def fake_run(cmd, env=None, **kwargs):
            captured["cmd"] = list(cmd)
            return subprocess.CompletedProcess(cmd, 0)

        monkeypatch.setattr("minivllm.distributed.bootstrap.subprocess.run", fake_run)

        with pytest.raises(SystemExit) as excinfo:
            main_from_env()

        assert excinfo.value.code == 0
        assert entry_argv(captured["cmd"]) == ["-m", "minivllm.server"]

    def test_missing_model_path_exits_with_message(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
    ):
        monkeypatch.delenv("MINIVLLM_MODEL_PATH", raising=False)

        with pytest.raises(SystemExit) as excinfo:
            main_from_env()

        assert excinfo.value.code == 1
        assert "MINIVLLM_MODEL_PATH" in capsys.readouterr().err

    def test_default_config_does_not_reexec(self, monkeypatch: pytest.MonkeyPatch):
        """默认配置（未设 MINIVLLM_TP_SIZE）不会自举，当前进程继续干活"""
        monkeypatch.setenv("MINIVLLM_MODEL_PATH", "/m")
        monkeypatch.delenv("MINIVLLM_TP_SIZE", raising=False)

        def boom(*args, **kwargs):  # pragma: no cover - 走到就说明逻辑错了
            raise AssertionError("TP 关闭时不应自举")

        monkeypatch.setattr("minivllm.distributed.bootstrap.subprocess.run", boom)

        config = ServeConfig.from_env()

        assert config.tensor_parallel_size == 1
        assert (
            maybe_reexec_as_torchrun(
                config.tensor_parallel_size,
                config.tp_backend,
                entry_module="minivllm.server",
                entry_args=[],
            )
            is None
        )


class TestInitLogger:
    def test_does_not_propagate(self):
        """自带 handler 的 logger 不再向 root 传播，避免入口下重复打印两遍"""
        from minivllm.utils import init_logger

        assert init_logger("minivllm.test.propagate").propagate is False

    def test_configure_logging_is_idempotent(self):
        import logging

        from minivllm.utils import configure_logging

        root = logging.getLogger()
        before = list(root.handlers)

        configure_logging()
        configure_logging()

        assert len(root.handlers) == max(len(before), 1)


def test_in_torchrun_reflects_env(monkeypatch: pytest.MonkeyPatch):
    from minivllm.distributed.bootstrap import in_torchrun

    for var in ("WORLD_SIZE", "RANK"):
        monkeypatch.delenv(var, raising=False)
    assert in_torchrun() is False

    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "0")
    assert in_torchrun() is True
