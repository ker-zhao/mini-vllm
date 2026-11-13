"""启动参数表（`launcher.OPTIONS`）与文档的一致性。

`OPTIONS` 同时驱动 argparse 与 `.env.local` 解析，"加一个参数要改几个地方"这件事
只允许剩下两处：`OPTIONS` 一行 + `ServeConfig` 一个字段。文档里的表格与示例文件
容易忘，所以用测试钉住。
"""

from pathlib import Path

import pytest

from minivllm.cli import build_parser
from minivllm.launcher import OPTIONS, ServeConfig

ROOT = Path(__file__).resolve().parents[1]


def test_option_dests_match_config_fields():
    """每个 OPTIONS.dest 都必须是 ServeConfig 的字段（否则 from_cli_args 会炸）"""
    field_names = set(ServeConfig.__dataclass_fields__)
    assert {option.dest for option in OPTIONS} == field_names


def test_every_option_has_a_cli_flag():
    """每个参数都能从命令行设置"""
    args = build_parser().parse_args(["serve", "--model", "/m"])
    assert set(vars(args)) == {option.dest for option in OPTIONS} | {"command", "verbose"}


def test_option_flags_are_unambiguous():
    """旗标不重复，且均为 --kebab-case"""
    flags = [flag for option in OPTIONS for flag in (option.flag, *option.aliases)]
    assert len(flags) == len(set(flags))
    assert all(flag.startswith("--") and "_" not in flag for flag in flags)


def test_env_names_are_documented():
    """.env.example 必须列出所有支持环境变量的参数"""
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    missing = [
        option.env for option in OPTIONS if option.env is not None and option.env not in example
    ]
    assert not missing, f".env.example 缺少: {missing}"


def test_cli_flags_are_documented():
    """docs/guide.md 的参数表必须列出所有 CLI 旗标"""
    guide = (ROOT / "docs" / "guide.md").read_text(encoding="utf-8")
    missing = [option.flag for option in OPTIONS if option.flag not in guide]
    assert not missing, f"docs/guide.md 参数表缺少: {missing}"


@pytest.mark.parametrize("option", OPTIONS, ids=lambda option: option.dest)
def test_defaults_are_valid(option):
    """默认值必须能通过该参数自己的校验（choices / 类型）"""
    if option.choices:
        assert option.default in option.choices
    assert isinstance(option.default, option.type)
