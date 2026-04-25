# -*- coding: utf-8 -*-

"""在线逐题训练：Teacher 生成 -> Student 全量 SFT -> OPD。"""

import json
import random
import shutil
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from transformers import AutoTokenizer

from .data_utils import append_jsonl, load_user_only_messages
from .env_utils import gpu_mem_gb, print_env_check_or_raise
from .loss_utils import jsd_loss
from .model_utils import ensure_local_model_path, load_causal_lm, load_tokenizer
from .monitor_utils import build_swanlab_tracker


def _fmt_seconds(seconds: float) -> str:
    """将秒数格式化为 HH:MM:SS。"""
    seconds = max(0, int(seconds))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def _short_text(text: str, max_chars: int = 200) -> str:
    """截断文本，避免日志过长。"""
    text = text.replace("\n", "\\n")
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def _token_text(tokenizer, token_id: int) -> str:
    """将 token id 转成可读字符串。"""
    text = tokenizer.decode([int(token_id)], skip_special_tokens=False)
    if text == "":
        text = "<empty>"
    return _short_text(text, max_chars=28)


def _build_sft_example(tokenizer, messages: List[Dict[str, str]], max_length: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """构造一条 SFT 样本的 input_ids / attention_mask / labels。"""
    if len(messages) < 2 or messages[-1].get("role") != "assistant":
        raise ValueError("SFT sample must end with assistant.")

    prompt_messages = messages[:-1]
    full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    prompt_text = tokenizer.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)

    full_ids = tokenizer(
        full_text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        add_special_tokens=False,
    )["input_ids"][0]
    prompt_ids = tokenizer(
        prompt_text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        add_special_tokens=False,
    )["input_ids"][0]

    if full_ids.numel() < 2:
        raise ValueError("Too short full sequence.")

    prompt_len = min(int(prompt_ids.numel()), int(full_ids.numel()) - 1)
    labels = full_ids.clone()
    labels[:prompt_len] = -100
    attention_mask = torch.ones_like(full_ids)
    return full_ids.unsqueeze(0), attention_mask.unsqueeze(0), labels.unsqueeze(0)


def _compute_sft_loss(logits: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """计算 SFT 交叉熵损失（float32）。"""
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    valid_tokens = int((shift_labels != -100).sum().item())
    if valid_tokens <= 0:
        raise ValueError("No supervised tokens after shift.")

    loss = F.cross_entropy(
        shift_logits.float().view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
    )
    return loss, shift_logits, shift_labels


def _build_sft_token_preview(tokenizer, shift_logits: torch.Tensor, shift_labels: torch.Tensor, preview_tokens: int) -> str:
    """构造 SFT token 级预览。"""
    if preview_tokens <= 0:
        return ""
    valid_pos = torch.nonzero(shift_labels[0] != -100, as_tuple=False).view(-1)
    if valid_pos.numel() == 0:
        return ""

    show_n = min(int(valid_pos.numel()), preview_tokens)
    lines = [
        f"[sft_token_preview] showing {show_n}/{int(valid_pos.numel())} supervised tokens",
        "[sft_token_preview] idx | gt_token | student_top1 | p_student(gt)",
    ]
    for i in range(show_n):
        pos = int(valid_pos[i].item())
        gt_id = int(shift_labels[0, pos].item())
        vec = shift_logits[0, pos].float()
        pred_id = int(torch.argmax(vec).item())
        p_gt = float(torch.softmax(vec, dim=-1)[gt_id].item())
        lines.append(
            f"[sft_token_preview] {i:03d} | {_token_text(tokenizer, gt_id)} | "
            f"{_token_text(tokenizer, pred_id)} | {p_gt:.6f}"
        )
    return "\n".join(lines)


def _build_opd_token_preview(
    tokenizer,
    generated_ids: torch.Tensor,
    prompt_len: int,
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    preview_tokens: int,
) -> str:
    """构造 OPD token 级预览（GT + student/teacher top1 + 对 GT 概率）。"""
    if preview_tokens <= 0:
        return ""
    total_len = int(generated_ids.shape[1])
    completion_len = max(total_len - prompt_len, 0)
    if completion_len <= 0:
        return ""

    show_n = min(completion_len, preview_tokens)
    lines = [
        f"[opd_token_preview] showing {show_n}/{completion_len} completion tokens",
        "[opd_token_preview] idx | gt_token | s_top1 | t_top1 | p_s(gt) | p_t(gt)",
    ]
    for i in range(show_n):
        input_pos = prompt_len + i
        logit_pos = input_pos - 1
        gt_id = int(generated_ids[0, input_pos].item())
        s_vec = student_logits[0, logit_pos].float()
        t_vec = teacher_logits[0, logit_pos].float()
        s_top = int(torch.argmax(s_vec).item())
        t_top = int(torch.argmax(t_vec).item())
        s_prob = torch.softmax(s_vec, dim=-1)
        t_prob = torch.softmax(t_vec, dim=-1)
        lines.append(
            f"[opd_token_preview] {i:03d} | {_token_text(tokenizer, gt_id)} | "
            f"{_token_text(tokenizer, s_top)} | {_token_text(tokenizer, t_top)} | "
            f"{float(s_prob[gt_id].item()):.6f} | {float(t_prob[gt_id].item()):.6f}"
        )
    return "\n".join(lines)


def _sample_from_current_and_replay(
    current_samples: List[List[Dict[str, str]]],
    replay_buffer: Deque[List[Dict[str, str]]],
    replay_ratio: float,
) -> List[Dict[str, str]]:
    """按 replay_ratio 从当前样本与回放池抽样。"""
    if replay_buffer and random.random() < replay_ratio:
        return random.choice(list(replay_buffer))
    return random.choice(current_samples)


def _optimizer_step_if_ready(
    student,
    optimizer,
    grad_clip: float,
    grad_accum_steps: int,
    accum_state: Dict[str, int],
) -> Tuple[bool, float]:
    """当达到累积步数时执行一步优化，返回(是否执行, grad_norm)。"""
    if accum_state["counter"] < grad_accum_steps:
        return False, 0.0

    # 先检查梯度是否 finite。
    for p in student.parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():
            optimizer.zero_grad(set_to_none=True)
            accum_state["counter"] = 0
            return False, float("nan")

    grad_norm = clip_grad_norm_(student.parameters(), max_norm=grad_clip)
    if torch.isnan(grad_norm) or torch.isinf(grad_norm):
        optimizer.zero_grad(set_to_none=True)
        accum_state["counter"] = 0
        return False, float("nan")

    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    accum_state["counter"] = 0
    return True, float(grad_norm)


def _save_checkpoint_with_retention(
    student,
    tokenizer,
    output_dir: Path,
    step: int,
    keep_last_checkpoints: int,
) -> None:
    """保存 checkpoint 并按步数清理旧 checkpoint。"""
    # 由环境变量/参数直接控制：
    # keep_last_checkpoints <= 0 时，不保存中间 checkpoint，仅保留最终模型。
    keep_n = int(keep_last_checkpoints)
    if keep_n <= 0:
        return

    ckpt_dir = output_dir / f"checkpoint-step-{step}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)
    print(f"[save] checkpoint saved: {ckpt_dir}")

    ckpts: List[Tuple[int, Path]] = []
    for p in output_dir.glob("checkpoint-step-*"):
        if not p.is_dir():
            continue
        suffix = p.name.replace("checkpoint-step-", "")
        try:
            s = int(suffix)
        except ValueError:
            continue
        ckpts.append((s, p))
    ckpts.sort(key=lambda x: x[0], reverse=True)

    for _, old_path in ckpts[keep_n:]:
        try:
            # 安全检查：仅允许删除 output_dir 下的 checkpoint-step-* 目录。
            old_path_resolved = old_path.resolve()
            output_resolved = output_dir.resolve()
            if output_resolved in old_path_resolved.parents and old_path.name.startswith("checkpoint-step-"):
                shutil.rmtree(old_path_resolved)
                print(f"[save] removed old checkpoint: {old_path_resolved}")
        except Exception as exc:  # pylint: disable=broad-except
            print(f"[warn] failed to remove old checkpoint {old_path}: {exc}")


def _generate_answers_for_question(
    teacher,
    teacher_tokenizer,
    question_messages: List[Dict[str, str]],
    answers_per_question: int,
    max_prompt_length: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> List[str]:
    """对单个问题生成多条 teacher 回答。"""
    prompt_text = teacher_tokenizer.apply_chat_template(question_messages, tokenize=False, add_generation_prompt=True)
    prompt_inputs = teacher_tokenizer(
        prompt_text,
        return_tensors="pt",
        truncation=True,
        max_length=max_prompt_length,
    )
    prompt_ids = prompt_inputs["input_ids"].to("cuda:1")
    prompt_mask = prompt_inputs["attention_mask"].to("cuda:1")
    prompt_len = int(prompt_ids.shape[1])

    answers: List[str] = []
    for _ in range(answers_per_question):
        with torch.no_grad():
            generated_ids = teacher.generate(
                input_ids=prompt_ids,
                attention_mask=prompt_mask,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
                pad_token_id=teacher_tokenizer.eos_token_id,
            )
        completion_ids = generated_ids[:, prompt_len:]
        text = teacher_tokenizer.decode(completion_ids[0], skip_special_tokens=True).strip()
        if text:
            answers.append(text)
    return answers


def run_training(args) -> None:
    """执行在线逐题训练。"""
    print_env_check_or_raise()
    tracker = build_swanlab_tracker(args)

    if args.use_4bit_student:
        raise RuntimeError("Full SFT + OPD mode does not support --use_4bit_student.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "training_log.jsonl"
    generated_log_path = Path(args.generated_log_path) if args.generated_log_path else (output_dir / "generated_online.jsonl")
    generated_log_path.parent.mkdir(parents=True, exist_ok=True)

    project_dir = Path(__file__).resolve().parent.parent
    model_root = project_dir / "model"
    model_root.mkdir(parents=True, exist_ok=True)

    student_model_path = ensure_local_model_path(args.student_model_name, model_root)
    teacher_model_path = ensure_local_model_path(args.teacher_model_name, model_root)
    print(f"[model] student local path: {student_model_path}")
    print(f"[model] teacher local path: {teacher_model_path}")

    questions = load_user_only_messages(args.data_path, args.max_samples)
    if args.online_max_questions is not None:
        questions = questions[: args.online_max_questions]
    total_questions = len(questions)
    print(f"[online] total questions: {total_questions}")

    # Teacher 在 cuda:1，仅生成。
    teacher_tokenizer = AutoTokenizer.from_pretrained(teacher_model_path, trust_remote_code=True)
    if teacher_tokenizer.pad_token is None:
        teacher_tokenizer.pad_token = teacher_tokenizer.eos_token
    teacher = load_causal_lm(
        model_path=teacher_model_path,
        device="cuda:1",
        use_4bit=args.use_4bit_teacher,
        role_name="teacher",
    )
    teacher.eval()
    teacher.requires_grad_(False)
    teacher.config.use_cache = True

    # Student 在 cuda:0，全量训练。
    student_tokenizer = load_tokenizer(student_model_path)
    student = load_causal_lm(
        model_path=student_model_path,
        device="cuda:0",
        use_4bit=False,
        role_name="student",
    )
    student.train()
    student.gradient_checkpointing_enable()
    student.config.use_cache = False

    # 优化器。
    if args.use_8bit_optimizer:
        try:
            import bitsandbytes as bnb

            optimizer = bnb.optim.AdamW8bit(
                student.parameters(),
                lr=args.learning_rate,
                weight_decay=args.weight_decay,
            )
            print("[train] optimizer: AdamW8bit")
        except Exception as exc:  # pylint: disable=broad-except
            print(f"[warn] AdamW8bit unavailable, fallback AdamW: {exc}")
            optimizer = AdamW(student.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    else:
        optimizer = AdamW(student.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
        print("[train] optimizer: AdamW")
    optimizer.zero_grad(set_to_none=True)

    replay_buffer: Deque[List[Dict[str, str]]] = deque(maxlen=args.replay_buffer_size)
    accum_state = {"counter": 0}
    global_step = 0
    sft_step_count = 0
    opd_step_count = 0
    train_start = time.time()
    first_loss: Optional[float] = None
    best_loss = float("inf")

    # 异常统计。
    nan_loss_count = 0
    grad_skip_count = 0
    zero_completion_count = 0

    try:
        with generated_log_path.open("w", encoding="utf-8") as gen_f:
            for q_idx, q_messages in enumerate(questions):
                if global_step >= args.max_steps:
                    break

                # ---------- 阶段A：Teacher 对当前问题生成多条答案 ----------
                teacher_answers = _generate_answers_for_question(
                    teacher=teacher,
                    teacher_tokenizer=teacher_tokenizer,
                    question_messages=q_messages,
                    answers_per_question=args.teacher_answers_per_question,
                    max_prompt_length=args.max_prompt_length,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.teacher_temperature,
                    top_p=args.teacher_top_p,
                )
                if not teacher_answers:
                    print(f"[warn] q={q_idx} teacher produced 0 answers, skip question.")
                    continue

                current_sft_samples: List[List[Dict[str, str]]] = []
                for a_idx, answer in enumerate(teacher_answers):
                    sample = [dict(m) for m in q_messages] + [{"role": "assistant", "content": answer}]
                    current_sft_samples.append(sample)
                    replay_buffer.append(sample)
                    gen_f.write(
                        json.dumps(
                            {"question_idx": q_idx, "answer_idx": a_idx, "messages": sample},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                gen_f.flush()

                print(
                    f"[online] q={q_idx + 1}/{total_questions} generated_answers={len(current_sft_samples)} "
                    f"example={_short_text(current_sft_samples[0][-1]['content'])}"
                )

                # ---------- 阶段B：对当前问题做小步 SFT ----------
                for _ in range(args.sft_steps_per_question):
                    if global_step >= args.max_steps:
                        break
                    picked = _sample_from_current_and_replay(
                        current_samples=current_sft_samples,
                        replay_buffer=replay_buffer,
                        replay_ratio=args.replay_ratio,
                    )
                    try:
                        input_ids, attention_mask, labels = _build_sft_example(
                            tokenizer=student_tokenizer,
                            messages=picked,
                            max_length=args.sft_max_seq_length,
                        )
                    except ValueError:
                        continue

                    input_ids = input_ids.to("cuda:0")
                    attention_mask = attention_mask.to("cuda:0")
                    labels = labels.to("cuda:0")

                    outputs = student(input_ids=input_ids, attention_mask=attention_mask)
                    try:
                        loss, shift_logits, shift_labels = _compute_sft_loss(outputs.logits, labels)
                    except ValueError:
                        continue

                    if torch.isnan(loss) or torch.isinf(loss):
                        nan_loss_count += 1
                        optimizer.zero_grad(set_to_none=True)
                        continue

                    (loss / args.gradient_accumulation_steps).backward()
                    accum_state["counter"] += 1
                    stepped, grad_norm = _optimizer_step_if_ready(
                        student=student,
                        optimizer=optimizer,
                        grad_clip=args.grad_clip,
                        grad_accum_steps=args.gradient_accumulation_steps,
                        accum_state=accum_state,
                    )
                    if not stepped and (grad_norm != grad_norm):
                        grad_skip_count += 1

                    if stepped:
                        global_step += 1
                        sft_step_count += 1
                        loss_value = float(loss.item())
                        first_loss = loss_value if first_loss is None else first_loss
                        best_loss = min(best_loss, loss_value)

                        elapsed = time.time() - train_start
                        eta_sec = 0.0
                        if global_step > 0 and args.max_steps > global_step:
                            eta_sec = elapsed / global_step * (args.max_steps - global_step)

                        student_mem = gpu_mem_gb(0)
                        teacher_mem = gpu_mem_gb(1)
                        improve_pct = ((first_loss - loss_value) / first_loss * 100.0) if first_loss and first_loss > 0 else 0.0

                        token_preview = ""
                        if args.print_token_preview and global_step % args.log_steps == 0:
                            token_preview = _build_sft_token_preview(
                                tokenizer=student_tokenizer,
                                shift_logits=shift_logits.detach(),
                                shift_labels=shift_labels.detach(),
                                preview_tokens=args.preview_tokens,
                            )

                        append_jsonl(
                            log_path,
                            {
                                "time": datetime.now().isoformat(),
                                "stage": "sft",
                                "question_idx": q_idx,
                                "step": global_step,
                                "loss": loss_value,
                                "best_loss": best_loss,
                                "improve_pct": improve_pct,
                                "grad_norm": grad_norm,
                                "student_gpu_mem_gb": round(student_mem, 4),
                                "teacher_gpu_mem_gb": round(teacher_mem, 4),
                            },
                        )
                        tracker.log(
                            {
                                "train/loss": loss_value,
                                "train/best_loss": best_loss,
                                "train/improve_pct": improve_pct,
                                "train/grad_norm": grad_norm,
                                "train/student_gpu_mem_gb": student_mem,
                                "train/teacher_gpu_mem_gb": teacher_mem,
                                "train/stage_id": 0.0,
                                "train/global_step": global_step,
                            },
                            step=global_step,
                        )

                        if global_step % args.log_steps == 0:
                            print(
                                f"[sft] q={q_idx + 1}/{total_questions} step={global_step}/{args.max_steps} "
                                f"loss={loss_value:.6f} best={best_loss:.6f} improve={improve_pct:.2f}% "
                                f"grad={grad_norm:.4f} mem(s/t)={student_mem:.2f}/{teacher_mem:.2f}GB "
                                f"elapsed={_fmt_seconds(elapsed)} eta={_fmt_seconds(eta_sec)}"
                            )
                            print(f"[sft] prompt={_short_text(q_messages[0]['content'])}")
                            print(f"[sft] answer={_short_text(picked[-1]['content'])}")
                            if token_preview:
                                print(token_preview)

                        if global_step % args.save_steps == 0:
                            _save_checkpoint_with_retention(
                                student=student,
                                tokenizer=student_tokenizer,
                                output_dir=output_dir,
                                step=global_step,
                                keep_last_checkpoints=args.keep_last_checkpoints,
                            )

                    del outputs, shift_logits, shift_labels, input_ids, attention_mask, labels

                # ---------- 阶段C：对当前问题做小步 OPD ----------
                for _ in range(args.opd_steps_per_question):
                    if global_step >= args.max_steps:
                        break

                    prompt_text = student_tokenizer.apply_chat_template(q_messages, tokenize=False, add_generation_prompt=True)
                    prompt_inputs = student_tokenizer(
                        prompt_text,
                        return_tensors="pt",
                        truncation=True,
                        max_length=args.max_prompt_length,
                    )
                    prompt_ids = prompt_inputs["input_ids"].to("cuda:0")
                    prompt_mask = prompt_inputs["attention_mask"].to("cuda:0")
                    prompt_len = int(prompt_ids.shape[1])

                    student.eval()
                    with torch.no_grad():
                        generated_ids = student.generate(
                            input_ids=prompt_ids,
                            attention_mask=prompt_mask,
                            do_sample=True,
                            temperature=args.opd_rollout_temperature,
                            top_p=args.opd_rollout_top_p,
                            max_new_tokens=args.opd_max_new_tokens,
                            pad_token_id=student_tokenizer.eos_token_id,
                        )
                    student.train()

                    total_len = int(generated_ids.shape[1])
                    if total_len <= prompt_len:
                        zero_completion_count += 1
                        continue

                    student_input_ids = generated_ids.to("cuda:0")
                    teacher_input_ids = generated_ids.to("cuda:1")
                    student_attn = torch.ones_like(student_input_ids, device="cuda:0")
                    teacher_attn = torch.ones_like(teacher_input_ids, device="cuda:1")

                    try:
                        student_out = student(input_ids=student_input_ids, attention_mask=student_attn)
                        with torch.no_grad():
                            teacher_out = teacher(input_ids=teacher_input_ids, attention_mask=teacher_attn)
                    except RuntimeError as exc:
                        if "out of memory" in str(exc).lower():
                            torch.cuda.empty_cache()
                            continue
                        raise

                    student_logits = student_out.logits[:, :-1, :]
                    teacher_logits = teacher_out.logits[:, :-1, :].to(
                        device=student_logits.device,
                        dtype=student_logits.dtype,
                    )
                    completion_mask = torch.zeros((1, total_len), dtype=torch.float32, device=student_logits.device)
                    completion_mask[:, prompt_len:] = 1.0
                    loss_mask = completion_mask[:, 1:]

                    if int(loss_mask.sum().item()) <= 0:
                        continue

                    loss = jsd_loss(
                        student_logits=student_logits,
                        teacher_logits=teacher_logits,
                        mask=loss_mask,
                        temperature=args.opd_distill_temperature,
                    )
                    if torch.isnan(loss) or torch.isinf(loss):
                        nan_loss_count += 1
                        optimizer.zero_grad(set_to_none=True)
                        continue

                    (loss / args.gradient_accumulation_steps).backward()
                    accum_state["counter"] += 1
                    stepped, grad_norm = _optimizer_step_if_ready(
                        student=student,
                        optimizer=optimizer,
                        grad_clip=args.grad_clip,
                        grad_accum_steps=args.gradient_accumulation_steps,
                        accum_state=accum_state,
                    )
                    if not stepped and (grad_norm != grad_norm):
                        grad_skip_count += 1

                    if stepped:
                        global_step += 1
                        opd_step_count += 1
                        loss_value = float(loss.item())
                        first_loss = loss_value if first_loss is None else first_loss
                        best_loss = min(best_loss, loss_value)
                        improve_pct = ((first_loss - loss_value) / first_loss * 100.0) if first_loss and first_loss > 0 else 0.0

                        elapsed = time.time() - train_start
                        eta_sec = 0.0
                        if global_step > 0 and args.max_steps > global_step:
                            eta_sec = elapsed / global_step * (args.max_steps - global_step)

                        student_mem = gpu_mem_gb(0)
                        teacher_mem = gpu_mem_gb(1)
                        token_preview = ""
                        if args.print_token_preview and global_step % args.log_steps == 0:
                            token_preview = _build_opd_token_preview(
                                tokenizer=student_tokenizer,
                                generated_ids=generated_ids,
                                prompt_len=prompt_len,
                                student_logits=student_logits.detach(),
                                teacher_logits=teacher_logits.detach(),
                                preview_tokens=args.preview_tokens,
                            )

                        completion_text = student_tokenizer.decode(generated_ids[0, prompt_len:], skip_special_tokens=True).strip()
                        append_jsonl(
                            log_path,
                            {
                                "time": datetime.now().isoformat(),
                                "stage": "opd",
                                "question_idx": q_idx,
                                "step": global_step,
                                "loss": loss_value,
                                "best_loss": best_loss,
                                "improve_pct": improve_pct,
                                "grad_norm": grad_norm,
                                "student_gpu_mem_gb": round(student_mem, 4),
                                "teacher_gpu_mem_gb": round(teacher_mem, 4),
                            },
                        )
                        tracker.log(
                            {
                                "train/loss": loss_value,
                                "train/best_loss": best_loss,
                                "train/improve_pct": improve_pct,
                                "train/grad_norm": grad_norm,
                                "train/student_gpu_mem_gb": student_mem,
                                "train/teacher_gpu_mem_gb": teacher_mem,
                                "train/stage_id": 1.0,
                                "train/global_step": global_step,
                            },
                            step=global_step,
                        )

                        if global_step % args.log_steps == 0:
                            print(
                                f"[opd] q={q_idx + 1}/{total_questions} step={global_step}/{args.max_steps} "
                                f"loss={loss_value:.6f} best={best_loss:.6f} improve={improve_pct:.2f}% "
                                f"grad={grad_norm:.4f} mem(s/t)={student_mem:.2f}/{teacher_mem:.2f}GB "
                                f"elapsed={_fmt_seconds(elapsed)} eta={_fmt_seconds(eta_sec)}"
                            )
                            print(f"[opd] prompt={_short_text(q_messages[0]['content'])}")
                            print(f"[opd] student_completion={_short_text(completion_text)}")
                            if token_preview:
                                print(token_preview)

                        if global_step % args.save_steps == 0:
                            _save_checkpoint_with_retention(
                                student=student,
                                tokenizer=student_tokenizer,
                                output_dir=output_dir,
                                step=global_step,
                                keep_last_checkpoints=args.keep_last_checkpoints,
                            )

                    del student_out, teacher_out, student_logits, teacher_logits

                if global_step >= args.max_steps:
                    break

        # 收尾梯度刷新。
        if accum_state["counter"] > 0 and global_step < args.max_steps:
            stepped, grad_norm = _optimizer_step_if_ready(
                student=student,
                optimizer=optimizer,
                grad_clip=args.grad_clip,
                grad_accum_steps=accum_state["counter"],
                accum_state=accum_state,
            )
            if stepped:
                global_step += 1

        final_dir = output_dir / "final_student"
        final_dir.mkdir(parents=True, exist_ok=True)
        student.save_pretrained(final_dir)
        student_tokenizer.save_pretrained(final_dir)
        print(f"[save] final student model + tokenizer: {final_dir}")
        print(f"[save] generated log: {generated_log_path}")
        print(f"[save] training log: {log_path}")
        print(
            f"[done] online training finished: global_step={global_step}, "
            f"sft_steps={sft_step_count}, opd_steps={opd_step_count}, "
            f"nan_loss={nan_loss_count}, grad_skip={grad_skip_count}, zero_completion={zero_completion_count}"
        )
    finally:
        tracker.finish()
