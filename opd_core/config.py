# -*- coding: utf-8 -*-

"""命令行参数与 .env 环境变量配置（逐题在线：Teacher->SFT->OPD）。"""

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv


def project_root() -> Path:
    """返回项目根目录。"""
    return Path(__file__).resolve().parent.parent


def _load_project_dotenv() -> None:
    """加载项目根目录 .env。"""
    load_dotenv(dotenv_path=project_root() / ".env", override=False)


def _env_str(name: str, default: str) -> str:
    """读取字符串环境变量。"""
    return os.getenv(name, default)


def _env_int(name: str, default: int) -> int:
    """读取整数环境变量。"""
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    """读取浮点环境变量。"""
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    """读取布尔环境变量。"""
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on", "y"}


def default_data_path() -> str:
    """默认数据路径。"""
    return str(project_root() / "data" / "opd_prompts_qwen_user_only.jsonl")


def default_output_dir() -> str:
    """默认输出路径。"""
    return str(project_root() / "outputs")


def parse_args() -> argparse.Namespace:
    """解析参数。"""
    _load_project_dotenv()
    parser = argparse.ArgumentParser(description="Online per-question training: teacher -> full SFT -> OPD")

    # 路径
    parser.add_argument("--data_path", type=str, default=_env_str("OPD_DATA_PATH", default_data_path()))
    parser.add_argument("--output_dir", type=str, default=_env_str("OPD_OUTPUT_DIR", default_output_dir()))
    parser.add_argument(
        "--generated_log_path",
        type=str,
        default=_env_str("OPD_GENERATED_LOG_PATH", ""),
        help="Teacher generated sample log file path; empty -> output_dir/generated_online.jsonl",
    )

    # 模型
    parser.add_argument("--student_model_name", type=str, default=_env_str("OPD_STUDENT_MODEL_NAME", "Qwen/Qwen3-1.7B"))
    parser.add_argument("--teacher_model_name", type=str, default=_env_str("OPD_TEACHER_MODEL_NAME", "Qwen/Qwen3-4B"))
    parser.add_argument(
        "--use_4bit_teacher",
        action="store_true",
        default=_env_bool("OPD_USE_4BIT_TEACHER", True),
        help="Teacher uses 4bit to fit T4.",
    )
    parser.add_argument(
        "--use_4bit_student",
        action="store_true",
        default=_env_bool("OPD_USE_4BIT_STUDENT", False),
        help="Not supported in full SFT+OPD mode.",
    )

    # 数据规模与流程
    parser.add_argument("--max_samples", type=int, default=_env_int("OPD_MAX_SAMPLES", 0), help="<=0 means all")
    parser.add_argument(
        "--online_max_questions",
        type=int,
        default=_env_int("OPD_ONLINE_MAX_QUESTIONS", 0),
        help="Limit number of questions in online loop; <=0 means all",
    )
    parser.add_argument("--teacher_answers_per_question", type=int, default=_env_int("OPD_TEACHER_ANSWERS_PER_QUESTION", 10))

    # Teacher 生成
    parser.add_argument("--max_prompt_length", type=int, default=_env_int("OPD_MAX_PROMPT_LENGTH", 512))
    parser.add_argument("--max_new_tokens", type=int, default=_env_int("OPD_MAX_NEW_TOKENS", 96))
    parser.add_argument("--teacher_temperature", type=float, default=_env_float("OPD_TEACHER_TEMPERATURE", 0.8))
    parser.add_argument("--teacher_top_p", type=float, default=_env_float("OPD_TEACHER_TOP_P", 0.9))

    # Student SFT
    parser.add_argument("--learning_rate", type=float, default=_env_float("OPD_LEARNING_RATE", 5e-5))
    parser.add_argument("--weight_decay", type=float, default=_env_float("OPD_WEIGHT_DECAY", 0.01))
    parser.add_argument("--sft_steps_per_question", type=int, default=_env_int("OPD_SFT_STEPS_PER_QUESTION", 4))
    parser.add_argument("--sft_max_seq_length", type=int, default=_env_int("OPD_SFT_MAX_SEQ_LENGTH", 768))
    parser.add_argument(
        "--use_8bit_optimizer",
        action="store_true",
        default=_env_bool("OPD_USE_8BIT_OPTIMIZER", True),
        help="Use AdamW8bit to reduce optimizer memory.",
    )

    # OPD
    parser.add_argument("--opd_steps_per_question", type=int, default=_env_int("OPD_OPD_STEPS_PER_QUESTION", 4))
    parser.add_argument("--opd_max_new_tokens", type=int, default=_env_int("OPD_OPD_MAX_NEW_TOKENS", 64))
    parser.add_argument("--opd_rollout_temperature", type=float, default=_env_float("OPD_OPD_ROLLOUT_TEMPERATURE", 0.8))
    parser.add_argument("--opd_rollout_top_p", type=float, default=_env_float("OPD_OPD_ROLLOUT_TOP_P", 0.9))
    parser.add_argument("--opd_distill_temperature", type=float, default=_env_float("OPD_OPD_DISTILL_TEMPERATURE", 2.0))

    # 回放（防遗忘）
    parser.add_argument("--replay_buffer_size", type=int, default=_env_int("OPD_REPLAY_BUFFER_SIZE", 1000))
    parser.add_argument("--replay_ratio", type=float, default=_env_float("OPD_REPLAY_RATIO", 0.3))

    # 全局控制
    parser.add_argument("--max_steps", type=int, default=_env_int("OPD_MAX_STEPS", 200))
    parser.add_argument("--gradient_accumulation_steps", type=int, default=_env_int("OPD_GRAD_ACCUM_STEPS", 1))
    parser.add_argument("--grad_clip", type=float, default=_env_float("OPD_GRAD_CLIP", 1.0))
    parser.add_argument("--save_steps", type=int, default=_env_int("OPD_SAVE_STEPS", 20))
    parser.add_argument("--log_steps", type=int, default=_env_int("OPD_LOG_STEPS", 1))
    parser.add_argument(
        "--keep_last_checkpoints",
        type=int,
        default=_env_int("OPD_KEEP_LAST_CHECKPOINTS", 1),
        help="How many recent intermediate checkpoints to keep. <=0 disables intermediate checkpoint saving.",
    )

    # 诊断日志
    parser.add_argument("--print_token_preview", action="store_true", default=_env_bool("OPD_PRINT_TOKEN_PREVIEW", True))
    parser.add_argument("--preview_tokens", type=int, default=_env_int("OPD_PREVIEW_TOKENS", 8))

    # SwanLab
    parser.add_argument("--enable_swanlab", action="store_true", default=_env_bool("SWANLAB_ENABLE", False))
    parser.add_argument("--swanlab_project", type=str, default=_env_str("SWANLAB_PROJECT", "opd-online"))
    parser.add_argument("--swanlab_workspace", type=str, default=_env_str("SWANLAB_WORKSPACE", ""))
    parser.add_argument("--swanlab_experiment_name", type=str, default=_env_str("SWANLAB_EXPERIMENT_NAME", "qwen-online-sft-opd"))
    parser.add_argument(
        "--swanlab_mode",
        type=str,
        default=_env_str("SWANLAB_MODE", "offline"),
        choices=["cloud", "offline", "local", "disabled"],
    )
    parser.add_argument("--swanlab_logdir", type=str, default=_env_str("SWANLAB_LOGDIR", "swanlog"))
    parser.add_argument("--swanlab_api_key", type=str, default=_env_str("SWANLAB_API_KEY", ""))
    parser.add_argument("--swanlab_host", type=str, default=_env_str("SWANLAB_HOST", ""))

    args = parser.parse_args()
    if args.max_samples is not None and args.max_samples <= 0:
        args.max_samples = None
    if args.online_max_questions <= 0:
        args.online_max_questions = None
    return args
