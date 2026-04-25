# -*- coding: utf-8 -*-

"""JSONL 数据读取与日志写入工具。"""

import json
from pathlib import Path
from typing import Dict, List, Optional


def load_user_only_messages(data_path: str, max_samples: Optional[int] = None) -> List[List[Dict[str, str]]]:
    """读取 JSONL，并仅保留 role=user 的消息列表。"""
    file_path = Path(data_path)
    if not file_path.exists():
        raise FileNotFoundError(f"数据文件不存在：{data_path}")

    samples: List[List[Dict[str, str]]] = []
    with file_path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSON 解析失败，行号={line_idx}，文件={data_path}") from exc

            messages = obj.get("messages", [])
            if not isinstance(messages, list):
                continue

            user_messages: List[Dict[str, str]] = []
            for msg in messages:
                if not isinstance(msg, dict):
                    continue
                if msg.get("role") == "user":
                    content = str(msg.get("content", "")).strip()
                    if content:
                        user_messages.append({"role": "user", "content": content})

            if user_messages:
                samples.append(user_messages)

            if max_samples is not None and len(samples) >= max_samples:
                break

    print(f"[data] loaded samples: {len(samples)}")
    for idx, sample in enumerate(samples[:3], start=1):
        print(f"[data] sample_{idx}: {sample}")

    if not samples:
        raise RuntimeError("未读取到有效样本（至少需要包含 role=user 的消息）。")

    return samples


def append_jsonl(log_path: Path, payload: Dict) -> None:
    """向 JSONL 日志文件追加一行字典内容。"""
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")

