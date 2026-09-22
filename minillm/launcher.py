"""推理服务的启动逻辑，CLI 与 env 两种入口共用。

``minillm serve ...``（参数来自 argparse）与 ``python -m minillm.server``（参数来自
环境变量，供 IDE 调试）只是**配置来源不同**，启动流程完全一致：必要时自举成
torchrun → 建应用 → driver 跑 uvicorn / 非 driver 等待停机 → 销毁 process group。
两条入口都只调用 :func:`run_server`，避免再次出现「一边改了另一边忘了」的偏差。

本模块顶层只导入标准库与 :mod:`minillm.utils.logger`：fastapi / uvicorn / torch 与
自举模块都在 :func:`run_server` 内部延迟导入。这既保证没装 ``minillm[server]`` 时
``minillm --help`` 依然可用（ImportError 在 run_server 里被转成安装提示），也让它
能安全地放在包顶层 —— 放进 ``minillm/server/`` 会因 ``server/__init__.py`` 导入
``app`` 而连带拖入 fastapi，把上面那条保证破坏掉。
"""

import argparse
import logging
import os
import signal
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from minillm.utils.logger import configure_logging

logger = logging.getLogger(__name__)

# 与 CLI 的 --scheduling-policy / --tp-backend choices 保持一致
_SCHEDULING_POLICIES = ("fcfs", "priority")
_TP_BACKENDS = ("auto", "nccl", "gloo")

# 沿用 minillm.triton_ops.switch 的布尔取值约定
_ENABLED_VALUES = {"1", "true", "yes", "on"}
_DISABLED_VALUES = {"0", "false", "no", "off"}


def _env_str(env: Mapping[str, str], name: str, default: str) -> str:
    value = env.get(name, "").strip()
    return value or default


def _env_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} 必须是整数，当前为 {raw!r}") from exc


def _env_flag(env: Mapping[str, str], name: str, default: bool) -> bool:
    raw = env.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in _ENABLED_VALUES:
        return True
    if raw in _DISABLED_VALUES:
        return False
    raise ValueError(
        f"{name} 的取值无法识别: {raw!r}，可选 {sorted(_ENABLED_VALUES | _DISABLED_VALUES)} 或留空"
    )


def _env_choice(env: Mapping[str, str], name: str, default: str, allowed: Sequence[str]) -> str:
    value = _env_str(env, name, default)
    if value not in allowed:
        raise ValueError(f"{name} 的取值无法识别: {value!r}，可选 {list(allowed)}")
    return value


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
    enable_cors: bool = True
    tensor_parallel_size: int = 1
    tp_backend: str = "auto"
    # 仅 CLI 有 --reload；env 入口恒为 False（IDE 调试下 reload 也无法工作）
    reload: bool = False

    @classmethod
    def from_cli_args(cls, args: argparse.Namespace) -> "ServeConfig":
        """
        从 argparse.Namespace 构造。

        统一用 ``getattr`` 取字段：新增 CLI 开关时不会连带炸掉这里的映射，
        手工构造的残缺 Namespace（测试）也能用。
        注意三处字段名不同：``model → model_path``、
        ``max_batch_tokens → max_num_batched_tokens``、``disable_cors → enable_cors``（取反）。
        """
        return cls(
            model_path=getattr(args, "model", ""),
            host=getattr(args, "host", "0.0.0.0"),
            port=getattr(args, "port", 8000),
            device=getattr(args, "device", "cuda"),
            max_concurrent=getattr(args, "max_concurrent", 8),
            max_model_len=getattr(args, "max_model_len", 2048),
            max_num_batched_tokens=getattr(args, "max_batch_tokens", 2048),
            scheduling_policy=getattr(args, "scheduling_policy", "fcfs"),
            enable_cors=not getattr(args, "disable_cors", False),
            tensor_parallel_size=getattr(args, "tp_size", 1),
            tp_backend=getattr(args, "tp_backend", "auto"),
            reload=getattr(args, "reload", False),
        )

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "ServeConfig":
        """
        从 ``MINILLM_*`` 环境变量构造（``env=None`` 表示 ``os.environ``）。

        这是 env 启动方式（``python -m minillm.server`` + ``.env.local``）的唯一
        配置入口；变量名与默认值都收敛在这里，不再散落各处。

        Raises:
            ValueError: 缺少 ``MINILLM_MODEL_PATH``，或整型/布尔/枚举取值非法，
                异常消息里带变量名，便于直接看出是哪个变量写错了
        """
        env = os.environ if env is None else env

        model_path = env.get("MINILLM_MODEL_PATH", "").strip()
        if not model_path:
            raise ValueError(
                "未设置 MINILLM_MODEL_PATH 环境变量。"
                "请复制 .env.example 为 .env.local 并填写模型路径"
                "（终端运行需先 `set -a; source .env.local; set +a`）"
            )

        return cls(
            model_path=model_path,
            host=_env_str(env, "MINILLM_HOST", "0.0.0.0"),
            port=_env_int(env, "MINILLM_PORT", 8000),
            device=_env_str(env, "MINILLM_DEVICE", "cuda"),
            max_concurrent=_env_int(env, "MINILLM_MAX_CONCURRENT", 8),
            max_model_len=_env_int(env, "MINILLM_MAX_MODEL_LEN", 2048),
            max_num_batched_tokens=_env_int(env, "MINILLM_MAX_BATCH_TOKENS", 2048),
            scheduling_policy=_env_choice(
                env, "MINILLM_SCHEDULING_POLICY", "fcfs", _SCHEDULING_POLICIES
            ),
            enable_cors=not _env_flag(env, "MINILLM_DISABLE_CORS", False),
            tensor_parallel_size=_env_int(env, "MINILLM_TP_SIZE", 1),
            tp_backend=_env_choice(env, "MINILLM_TP_BACKEND", "auto", _TP_BACKENDS),
        )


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
            :func:`~minillm.distributed.bootstrap.maybe_reexec_as_torchrun`）
        entry_args: 该入口模块的原始参数
    """
    tp_size = config.tensor_parallel_size
    tp_backend = config.tp_backend

    if config.reload and tp_size > 1:
        logger.error("--reload 与 --tp-size > 1 不兼容：重载会重建 process group")
        sys.exit(2)

    # 不在 torchrun 环境下时，用 torchrun 把自己重新拉起 N 个进程
    from minillm.distributed.bootstrap import maybe_reexec_as_torchrun

    reexec_code = maybe_reexec_as_torchrun(
        tp_size, tp_backend, entry_module=entry_module, entry_args=list(entry_args)
    )
    if reexec_code is not None:
        sys.exit(reexec_code)

    try:
        # 导入依赖
        import uvicorn

        from minillm.distributed.context import destroy_distributed
        from minillm.distributed.switch import is_driver
        from minillm.server import create_app
        from minillm.server.dependencies import app_state

        logger.info("=" * 60)
        logger.info("miniLLM Inference Server")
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
            enable_cors=config.enable_cors,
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
        logger.error("  pip install 'minillm[server]'")
        sys.exit(1)
    except KeyboardInterrupt:
        logger.info("\nServer stopped by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Failed to start server: {e}", exc_info=True)
        sys.exit(1)


def main_from_env() -> None:
    """
    ``python -m minillm.server`` 的入口：配置全部来自 ``MINILLM_*`` 环境变量。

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

    run_server(config, entry_module="minillm.server", entry_args=[])
