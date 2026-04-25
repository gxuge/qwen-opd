# -*- coding: utf-8 -*-

"""GPU 环境检查与显存查询工具。"""

import torch


def print_env_check_or_raise() -> None:
    """打印 CUDA 基本信息，并在 GPU 数量不足时抛出清晰异常。"""
    print(f"[env] torch.cuda.is_available(): {torch.cuda.is_available()}")
    print(f"[env] torch.cuda.device_count(): {torch.cuda.device_count()}")

    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            total_gb = props.total_memory / (1024**3)
            print(f"[env] GPU {i}: {props.name} | total VRAM: {total_gb:.2f} GB")

    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        raise RuntimeError(
            "本脚本建议在 2 张 GPU 上运行（例如 Kaggle T4×2）。当前检测到 GPU 数量 < 2。"
            "如果要单卡运行，需要你手动修改 student/teacher 的 device_map。"
        )


def gpu_mem_gb(device_idx: int) -> float:
    """返回指定 GPU 当前已分配显存（单位 GB）。"""
    return torch.cuda.memory_allocated(device_idx) / (1024**3)

