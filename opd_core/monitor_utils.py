# -*- coding: utf-8 -*-

"""SwanLab 监控封装：支持可选启用，未启用时自动降级为 no-op。"""

from typing import Any, Dict, Optional


class SwanLabTracker:
    """统一封装 SwanLab 的 init/log/finish，避免训练逻辑散落判断。"""

    def __init__(self, run: Optional[Any], enabled: bool):
        """构造跟踪器实例。"""
        self._run = run
        self.enabled = enabled

    def log(self, data: Dict[str, Any], step: Optional[int] = None) -> None:
        """记录标量指标；未启用时静默跳过。"""
        if not self.enabled or self._run is None:
            return
        self._run.log(data, step=step)

    def finish(self) -> None:
        """结束 SwanLab 实验；未启用时静默跳过。"""
        if not self.enabled:
            return
        try:
            import swanlab

            swanlab.finish()
        except Exception as exc:  # pylint: disable=broad-except
            print(f"[warn] swanlab.finish failed: {exc}")


def build_swanlab_tracker(args) -> SwanLabTracker:
    """根据参数构建 SwanLab 跟踪器。"""
    if not getattr(args, "enable_swanlab", False):
        return SwanLabTracker(run=None, enabled=False)
    if getattr(args, "swanlab_mode", "") == "disabled":
        return SwanLabTracker(run=None, enabled=False)

    try:
        import swanlab
    except ImportError as exc:
        raise RuntimeError("SwanLab 未安装。请先 `pip install swanlab`。") from exc

    # 如果提供了 API Key，则在代码里显式登录。
    if args.swanlab_api_key:
        try:
            login_kwargs = {"api_key": args.swanlab_api_key, "save": False}
            if args.swanlab_host:
                login_kwargs["host"] = args.swanlab_host
            swanlab.login(**login_kwargs)
        except Exception as exc:  # pylint: disable=broad-except
            print(f"[warn] swanlab.login failed, continue without swanlab: {exc}")
            return SwanLabTracker(run=None, enabled=False)

    # 初始化实验，记录本次训练配置。
    init_kwargs = {
        "project": args.swanlab_project,
        "experiment_name": args.swanlab_experiment_name,
        "config": vars(args),
        "mode": args.swanlab_mode,
        "logdir": args.swanlab_logdir,
    }
    if args.swanlab_workspace:
        init_kwargs["workspace"] = args.swanlab_workspace

    try:
        run = swanlab.init(**init_kwargs)
    except Exception as exc:  # pylint: disable=broad-except
        print(f"[warn] swanlab.init failed, continue without swanlab: {exc}")
        return SwanLabTracker(run=None, enabled=False)
    print("[swanlab] tracking enabled")
    return SwanLabTracker(run=run, enabled=True)
