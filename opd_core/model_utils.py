# -*- coding: utf-8 -*-

"""模型下载、路径解析、加载与 LoRA 配置工具。"""

from pathlib import Path
from typing import Dict, Tuple

import torch
from huggingface_hub import snapshot_download
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, PreTrainedTokenizerBase


def sanitize_repo_id(model_name: str) -> str:
    """将模型仓库 ID 转为可作为目录名的字符串。"""
    return model_name.replace("/", "__").replace("\\", "__")


def is_local_path(model_name_or_path: str) -> bool:
    """判断给定模型参数是否是一个本地存在路径。"""
    return Path(model_name_or_path).exists()


def ensure_local_model_path(model_name_or_path: str, model_root: Path) -> str:
    """确保模型可在本地路径加载：若传入 HF ID 则下载到 model_root。"""
    if is_local_path(model_name_or_path):
        return str(Path(model_name_or_path).resolve())

    # 这里认为输入是 HF Hub 的 repo_id；统一下载到 kaggle_opd_qwen/model 目录。
    target_dir = model_root / sanitize_repo_id(model_name_or_path)
    marker = target_dir / "config.json"
    if marker.exists():
        print(f"[model] using local cached model: {target_dir}")
        return str(target_dir)

    print(f"[model] downloading '{model_name_or_path}' to '{target_dir}' ...")
    target_dir.mkdir(parents=True, exist_ok=True)
    try:
        snapshot_download(
            repo_id=model_name_or_path,
            local_dir=str(target_dir),
            local_dir_use_symlinks=False,
            token=False,
        )
    except Exception as exc:
        raise RuntimeError(
            f"模型下载失败：{model_name_or_path}。"
            "请检查模型 ID 是否存在、Kaggle Internet 是否开启，或手动替换为本地路径。"
        ) from exc
    return str(target_dir)


def get_bnb_4bit_config() -> BitsAndBytesConfig:
    """返回 bitsandbytes 4bit 量化配置。"""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )


def load_tokenizer(student_model_path: str) -> PreTrainedTokenizerBase:
    """加载 tokenizer，并在无 pad_token 时回退到 eos_token。"""
    try:
        tokenizer = AutoTokenizer.from_pretrained(student_model_path, trust_remote_code=True)
    except OSError as exc:
        raise RuntimeError(f"tokenizer 加载失败：{student_model_path}") from exc

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.eos_token_id is None:
        raise RuntimeError("tokenizer.eos_token_id 为空，无法安全进行生成。")
    return tokenizer


def load_causal_lm(
    model_path: str,
    device: str,
    use_4bit: bool,
    role_name: str,
) -> AutoModelForCausalLM:
    """加载因果语言模型到指定 GPU。"""
    model_kwargs: Dict = {
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
        "device_map": {"": device},
    }
    if use_4bit:
        model_kwargs["quantization_config"] = get_bnb_4bit_config()
    else:
        model_kwargs["torch_dtype"] = torch.float16

    print(f"[load] loading {role_name} from '{model_path}' on {device}")
    try:
        model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)
    except OSError as exc:
        raise RuntimeError(f"{role_name} 模型加载失败：{model_path}") from exc
    return model


def attach_lora_for_student(student, lora_r: int, lora_alpha: int, lora_dropout: float, use_4bit_student: bool):
    """为 student 模型挂载 LoRA，并返回可训练的 PEFT 模型。"""
    if use_4bit_student:
        # 4bit 场景下先做 k-bit 训练预处理，再挂 LoRA。
        student = prepare_model_for_kbit_training(student, use_gradient_checkpointing=True)

    lora_targets = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=lora_targets,
    )
    student = get_peft_model(student, config)
    student.print_trainable_parameters()
    return student


def build_student_teacher(
    student_model_path: str,
    teacher_model_path: str,
    use_4bit_student: bool,
    use_4bit_teacher: bool,
) -> Tuple[AutoModelForCausalLM, AutoModelForCausalLM]:
    """构建 student/teacher，并配置训练/推理状态。"""
    student = load_causal_lm(
        model_path=student_model_path,
        device="cuda:0",
        use_4bit=use_4bit_student,
        role_name="student",
    )
    teacher = load_causal_lm(
        model_path=teacher_model_path,
        device="cuda:1",
        use_4bit=use_4bit_teacher,
        role_name="teacher",
    )

    # 按需求设置模型行为。
    student.gradient_checkpointing_enable()
    student.config.use_cache = False
    teacher.config.use_cache = False
    teacher.eval()
    teacher.requires_grad_(False)
    return student, teacher
