#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""OPD/JSD 训练主入口脚本（Kaggle T4x2 最小可运行版）。"""

import torch

from opd_core.config import parse_args
from opd_core.trainer import run_training


def main() -> None:
    """解析参数并启动训练流程。"""
    args = parse_args()
    run_training(args)


if __name__ == "__main__":
    # 允许 TensorFloat-32，在 T4 上通常可以获得更好的吞吐。
    torch.backends.cuda.matmul.allow_tf32 = True
    main()
