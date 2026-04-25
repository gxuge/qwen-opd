# qwen-opd

Kaggle T4x2 上的在线逐题训练脚本，流程为：

1. Teacher 为当前问题采样多条答案
2. Student 对该题做小步 SFT
3. Student 对该题做小步 OPD(JSD)
4. 切换到下一题继续

## 目录

```text
kaggle_opd_qwen/
  train_opd_jsd.py
  .env
  .env.example
  opd_core/
    config.py
    trainer.py
    loss_utils.py
    model_utils.py
```

## 快速开始

```bash
cd /kaggle/working/kaggle_opd_qwen
pip install -r requirements.txt
python train_opd_jsd.py
```

## 关键配置（.env）

- `OPD_STUDENT_MODEL_NAME`
- `OPD_TEACHER_MODEL_NAME`
- `OPD_MAX_STEPS`
- `OPD_SFT_STEPS_PER_QUESTION`
- `OPD_OPD_STEPS_PER_QUESTION`
- `OPD_TEACHER_ANSWERS_PER_QUESTION`
- `OPD_KEEP_LAST_CHECKPOINTS`

说明：

- `OPD_KEEP_LAST_CHECKPOINTS <= 0`：不保存中间 checkpoint，只保留最终模型
- `OPD_KEEP_LAST_CHECKPOINTS > 0`：仅保留最近 N 个中间 checkpoint

## 输出

- `output/generated_online.jsonl`：teacher 生成样本日志
- `output/training_log.jsonl`：训练日志
- `output/checkpoint-step-xxx/`：中间 checkpoint（若启用）
- `output/final_student/`：最终 student 模型与 tokenizer
