"""推理服务的启动逻辑，CLI 与 env 两种入口共用。

``mini-vllm serve ...``（参数来自 argparse）与 ``python -m minivllm.server``（参数来自
环境变量，供 IDE 调试）只是**配置来源不同**，启动流程完全一致：必要时自举成
torchrun → 建应用 → driver 跑 uvicorn / 非 driver 等待停机 → 销毁 process group。
两条入口都只调用 :func:`run_server`，避免再次出现「一边改了另一边忘了」的偏差。

本模块顶层只导入标准库与 :mod:`minivllm.utils`：fastapi / uvicorn / torch 与
自举模块都在 :func:`run_server` 内部延迟导入。这既保证没装 ``minivllm[server]`` 时
``mini-vllm --help`` 依然可用（ImportError 在 run_server 里被转成安装提示），也让它
能安全地放在包顶层 —— 放进 ``minivllm/server/`` 会因 ``server/__init__.py`` 导入
``app`` 而连带拖入 fastapi，把上面那条保证破坏掉。
"""

import argparse
import logging
import os
import signal
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from minivllm.utils import configure_logging

logger = logging.getLogger(__name__)

# 沿用 minivllm.triton_ops.switch 的布尔取值约定
_ENABLED_VALUES = {"1", "true", "yes", "on"}
_DISABLED_VALUES = {"0", "false", "no", "off"}


@dataclass(frozen=True)
class Option:
    """一个启动参数在三种表示之间的对应关系。

    ``dest`` 同时是 ``ServeConfig`` 的字段名与 argparse 的 dest，因此
    "命令行旗标 → 配置字段 → 环境变量" 这条链上不存在改名，加参数只需加一行。
    """

    dest: str
    flag: str  # 主命令行旗标，如 "--max-concurrent"
    env: str | None  # 环境变量名；None 表示只支持 CLI
    type: type  # str / int / bool
    default: str | int | bool
    help: str
    aliases: tuple[str, ...] = ()  # 其他可接受的旗标写法
    choices: tuple[str, ...] = ()  # 非空时校验 CLI 与环境变量
    required: bool = False  # CLI 必填；env 入口缺省时报错


# 唯一的参数清单：argparse（CLI 入口）与 from_env（env 入口）都由它生成。
# 新增参数 = 在这里加一行 + 在 ServeConfig 里加一个字段。
OPTIONS: tuple[Option, ...] = (
    Option(
        "model_path",
        "--model",
        "MINIVLLM_MODEL_PATH",
        str,
        "",
        "模型路径（本地目录）",
        required=True,
    ),
    Option("host", "--host", "MINIVLLM_HOST", str, "0.0.0.0", "监听地址"),
    Option("port", "--port", "MINIVLLM_PORT", int, 8000, "监听端口"),
    Option("device", "--device", "MINIVLLM_DEVICE", str, "cuda", "运行设备：cuda / cuda:N / cpu"),
    Option(
        "max_concurrent", "--max-concurrent", "MINIVLLM_MAX_CONCURRENT", int, 8, "最大并发序列数"
    ),
    Option(
        "max_model_len", "--max-model-len", "MINIVLLM_MAX_MODEL_LEN", int, 2048, "单请求最大上下文"
    ),
    Option(
        "max_num_batched_tokens",
        "--max-batch-tokens",
        "MINIVLLM_MAX_BATCH_TOKENS",
        int,
        2048,
        "单批次 token 预算",
    ),
    Option(
        "scheduling_policy",
        "--scheduling-policy",
        "MINIVLLM_SCHEDULING_POLICY",
        str,
        "fcfs",
        "调度策略",
        choices=("fcfs", "priority"),
    ),
    Option("disable_cors", "--disable-cors", "MINIVLLM_DISABLE_CORS", bool, False, "禁用 CORS"),
    Option(
        "tensor_parallel_size",
        "--tensor-parallel-size",
        "MINIVLLM_TP_SIZE",
        int,
        1,
        "张量并行度，>1 时自动以 torchrun 拉起 N 个进程",
        aliases=("--tp-size",),
    ),
    Option(
        "tp_backend",
        "--tp-backend",
        "MINIVLLM_TP_BACKEND",
        str,
        "auto",
        "张量并行的集合通信后端",
        choices=("auto", "nccl", "gloo"),
    ),
    # env 入口恒为 False：IDE 调试下热重载无法工作
    Option("reload", "--reload", None, bool, False, "开发热重载（与 --tp-size > 1 不兼容）"),
)


def add_serve_arguments(parser: argparse.ArgumentParser) -> None:
    """把 :data:`OPTIONS` 注册成 argparse 参数（供 ``mini-vllm serve`` 使用）。"""
    for option in OPTIONS:
        help_text = option.help if option.required else f"{option.help}（默认: {option.default}）"
        kwargs: dict[str, Any] = {
            "dest": option.dest,
            "default": option.default,
            "help": help_text,
        }
        if option.type is bool:
            kwargs["action"] = "store_true"
        else:
            kwargs["type"] = option.type
        if option.choices:
            kwargs["choices"] = list(option.choices)
        if option.required:
            kwargs["required"] = True
        parser.add_argument(option.flag, *option.aliases, **kwargs)


def _parse_env(option: Option, raw: str) -> str | int | bool:
    """把一个环境变量的字符串取值转换成配置字段的类型。"""
    name = option.env
    if option.type is bool:
        value = raw.lower()
        if value in _ENABLED_VALUES:
            return True
        if value in _DISABLED_VALUES:
            return False
        raise ValueError(
            f"{name} 的取值无法识别: {raw!r}，"
            f"可选 {sorted(_ENABLED_VALUES | _DISABLED_VALUES)} 或留空"
        )
    if option.type is int:
        try:
            return int(raw)
        except ValueError as exc:
            raise ValueError(f"{name} 必须是整数，当前为 {raw!r}") from exc
    if option.choices and raw not in option.choices:
        raise ValueError(f"{name} 的取值无法识别: {raw!r}，可选 {list(option.choices)}")
    return raw


@dataclass(frozen=True)
class ServeConfig:
    """一次服务启动的完整配置；两种入口各自从命令行 / 环境变量构造。"""

    model_path: str
    host: str = "0.0.0.0"
    port: int = 8000
    device: str = "cuda"
    max_concurrent: int = 8
    max_model_len: int = 2048
    max_num_batched_tokens: int = 2048
    scheduling_policy: str = "fcfs"
    disable_cors: bool = False
    tensor_parallel_size: int = 1
    tp_backend: str = "auto"
    reload: bool = False

    @classmethod
    def from_cli_args(cls, args: argparse.Namespace) -> "ServeConfig":
        """从 argparse.Namespace 构造（字段名与 :data:`OPTIONS` 一一对应）。"""
        values: dict[str, Any] = {
            option.dest: getattr(args, option.dest, option.default) for option in OPTIONS
        }
        return cls(**values)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "ServeConfig":
        """
        从 ``MINIVLLM_*`` 环境变量构造（``env=None`` 表示 ``os.environ``）。

        这是 env 启动方式（``python -m minivllm.server`` + ``.env.local``）的唯一
        配置入口；变量名与默认值都由 :data:`OPTIONS` 给出。

        Raises:
            ValueError: 缺少 ``MINIVLLM_MODEL_PATH``，或整型/布尔/枚举取值非法，
                异常消息里带变量名，便于直接看出是哪个变量写错了
        """
        env = os.environ if env is None else env
        values: dict[str, Any] = {}

        for option in OPTIONS:
            raw = env.get(option.env, "").strip() if option.env else ""
            if raw:
                values[option.dest] = _parse_env(option, raw)
            elif option.required:
                raise ValueError(
                    f"未设置 {option.env} 环境变量。"
                    "请复制 .env.example 为 .env.local 并填写模型路径"
                    "（终端运行需先 `set -a; source .env.local; set +a`）"
                )
            else:
                values[option.dest] = option.default

        return cls(**values)


def install_follower_signal_handlers() -> None:
    """
    非 driver rank 的信号处理。

    非 driver 不跑 uvicorn，也就没有人安装信号处理器，默认行为是收到
    SIGINT/SIGTERM 时**立刻终止进程**。但此时它的 worker 线程正停在集合通信上，
    进程被直接杀掉会让 driver 的 broadcast 以 "pair closure" 失败。

    所以：第一次收到信号只记日志、继续等待 driver 广播退出指令；再收到一次才
    强制退出（给 driver 已经挂掉、等不到广播的情况留一个逃生口）。
    """
    state = {"count": 0}

    def _handle(signum: int, _frame) -> None:
        state["count"] += 1
        if state["count"] == 1:
            logger.info(
                "收到信号 %s：非 driver rank 继续等待 driver 广播退出指令"
                "（再收到一次信号将强制退出）",
                signum,
            )
            return
        logger.warning("再次收到信号 %s，非 driver rank 强制退出", signum)
        raise SystemExit(0)

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _handle)


def run_server(config: ServeConfig, *, entry_module: str, entry_args: Sequence[str]) -> None:
    """
    启动推理服务（两种入口的唯一实现）。

    流程：``--reload`` 与 ``tp > 1`` 互斥检查 → 必要时自举 → ``create_app``
    → driver 跑 uvicorn / 非 driver 等待停机 → 销毁 process group。

    Args:
        config: 启动配置
        entry_module: 自举成 torchrun 时要重新拉起的入口模块（见
            :func:`~minivllm.distributed.bootstrap.maybe_reexec_as_torchrun`）
        entry_args: 该入口模块的原始参数
    """
    tp_size = config.tensor_parallel_size
    tp_backend = config.tp_backend

    if config.reload and tp_size > 1:
        logger.error("--reload 与 --tp-size > 1 不兼容：重载会重建 process group")
        sys.exit(2)

    # 不在 torchrun 环境下时，用 torchrun 把自己重新拉起 N 个进程
    from minivllm.distributed.bootstrap import maybe_reexec_as_torchrun

    reexec_code = maybe_reexec_as_torchrun(
        tp_size, tp_backend, entry_module=entry_module, entry_args=list(entry_args)
    )
    if reexec_code is not None:
        sys.exit(reexec_code)

    try:
        # 导入依赖
        import uvicorn

        from minivllm.distributed.context import destroy_distributed
        from minivllm.distributed.switch import is_driver
        from minivllm.server import create_app
        from minivllm.server.state import app_state

        logger.info("=" * 60)
        logger.info("Mini-VLLM Inference Server")
        logger.info("=" * 60)
        logger.info(f"Model: {config.model_path}")
        logger.info(f"Device: {config.device}")
        logger.info(f"Host: {config.host}")
        logger.info(f"Port: {config.port}")
        logger.info(f"Max concurrent: {config.max_concurrent}")
        logger.info(f"Max model length: {config.max_model_len}")
        logger.info(f"Scheduling policy: {config.scheduling_policy}")
        logger.info(f"Tensor parallel size: {tp_size}")
        if tp_size > 1:
            logger.info(f"Tensor parallel backend: {tp_backend}")
        logger.info("=" * 60)

        # 创建应用（张量并行下会在此初始化 process group）。
        # 刻意留在下面那个 try/finally 之外：模型加载失败时应当立刻退出，
        # 不进 destroy_distributed 的 best-effort barrier —— NCCL 下那会退化
        # 成等看门狗超时，把「快速失败」变成「卡住」。
        app = create_app(
            model_path=config.model_path,
            device=config.device,
            max_concurrent=config.max_concurrent,
            max_model_len=config.max_model_len,
            max_num_batched_tokens=config.max_num_batched_tokens,
            scheduling_policy=config.scheduling_policy,
            enable_cors=not config.disable_cors,
            tensor_parallel_size=tp_size,
            tp_backend=tp_backend,
        )

        try:
            if is_driver():
                logger.info("\n✓ Server is ready!")
                logger.info(f"   API endpoint: http://{config.host}:{config.port}")
                logger.info(f"   Documentation: http://{config.host}:{config.port}/docs")
                logger.info(f"   Health check: http://{config.host}:{config.port}/health")
                logger.info("\nPress Ctrl+C to stop the server\n")

                # 启动服务器（reload 需要 fork 子进程，与 process group 冲突，
                # 上面已保证 tp_size > 1 时不会走到这里）
                uvicorn.run(
                    app,
                    host=config.host,
                    port=config.port,
                    log_level="info",
                    reload=config.reload,
                )
            else:
                # 非 driver：不提供 HTTP，只留在后台线程里参与集合通信，
                # 直到 driver 广播出 Shutdown（worker 线程退出后本调用返回）
                install_follower_signal_handlers()
                logger.info("\n非 driver rank：等待 driver 广播退出指令\n")
                inference_service = app_state.inference_service
                if inference_service is None:
                    raise RuntimeError("inference service 未初始化")
                inference_service.wait_until_shutdown()
        finally:
            # 所有 rank 都会走到这里，且此时 worker 线程均已退出，
            # 销毁 process group 是安全的
            destroy_distributed()

    except ImportError as e:
        logger.error(f"Missing dependency: {e}")
        logger.error("Please install server dependencies:")
        logger.error("  pip install 'minivllm[server]'")
        sys.exit(1)
    except KeyboardInterrupt:
        logger.info("\nServer stopped by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Failed to start server: {e}", exc_info=True)
        sys.exit(1)


def main_from_env() -> None:
    """
    ``python -m minivllm.server`` 的入口：配置全部来自 ``MINIVLLM_*`` 环境变量。

    IDE（VS Code / PyCharm）按 F5 调试时走的就是这条路，``.env.local`` 由 IDE 的
    envFile 机制注入。终端里直接运行需要自己注入，例如
    ``set -a; source .env.local; set +a``，本仓库不依赖 python-dotenv。
    """
    configure_logging()

    try:
        config = ServeConfig.from_env()
    except ValueError as exc:
        print(f"配置错误: {exc}", file=sys.stderr)
        sys.exit(1)

    run_server(config, entry_module="minivllm.server", entry_args=[])
