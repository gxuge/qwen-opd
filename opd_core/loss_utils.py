# -*- coding: utf-8 -*-

"""JSD 蒸馏损失函数定义。"""

import torch
import torch.nn.functional as F


def jsd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    mask: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """计算逐 token 掩码平均的 JSD 损失。"""
    if temperature <= 0:
        raise ValueError("temperature 必须大于 0。")

    # 温度缩放：蒸馏时用于平滑分布。
    student_scaled = student_logits / temperature
    teacher_scaled = teacher_logits / temperature

    # 计算对数概率与概率分布。
    student_log_probs = F.log_softmax(student_scaled, dim=-1)
    teacher_log_probs = F.log_softmax(teacher_scaled, dim=-1)
    student_probs = student_log_probs.exp().clamp_min(1e-8)
    teacher_probs = teacher_log_probs.exp().clamp_min(1e-8)

    # 构造 mixed 分布并做数值保护。
    mixed = 0.5 * (student_probs + teacher_probs)
    mixed = mixed / mixed.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    mixed = mixed.clamp_min(1e-8)

    # 注意：kl_div 的 input 是 log-prob，target 是 prob。
    kl_student = F.kl_div(student_log_probs, mixed, reduction="none").sum(dim=-1)
    kl_teacher = F.kl_div(teacher_log_probs, mixed, reduction="none").sum(dim=-1)
    jsd_per_token = 0.5 * (kl_student + kl_teacher)

    # 仅在 mask=1 的 token 上求均值。
    mask = mask.float()
    denom = mask.sum().clamp_min(1.0)
    return (jsd_per_token * mask).sum() / denom

