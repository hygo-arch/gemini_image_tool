"""Persistence helpers for gemini_image_tool.

Handles `app_state.json` (model / aspect ratio / prompt history / batch history)
with atomic writes and an in-process lock, plus CSV record appending.
"""

from __future__ import annotations

import csv
import json
import os
import threading
from datetime import datetime
from typing import Any, Iterable, List, Optional


_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATE_FILE = os.path.join(_BASE_DIR, "app_state.json")
RECORDS_CSV = os.path.join(_BASE_DIR, "generation_records.csv")

PROMPT_HISTORY_KEY = "prompt_history"
PROMPT_HISTORY_LIMIT = 10
BATCH_HISTORY_KEY = "batch_job_history"
BATCH_HISTORY_LIMIT = 50
# 历史下拉里「时间」与「任务名」分隔符（任务名里不会出现该串）
BATCH_HISTORY_SEP = " ||| "

# 同一进程内的所有 state 读改写共用一把锁，避免并发写覆盖
_state_lock = threading.Lock()


def _load_app_state_locked() -> dict:
    if not os.path.exists(STATE_FILE):
        return {}
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_app_state_locked(state: dict) -> None:
    tmp_path = STATE_FILE + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, STATE_FILE)


def load_app_state() -> dict:
    with _state_lock:
        return _load_app_state_locked()


def update_state(**kwargs: Any) -> dict:
    """Atomically load → merge → write. Returns the new state."""
    with _state_lock:
        state = _load_app_state_locked()
        state.update(kwargs)
        _write_app_state_locked(state)
        return state


# --------------------------------------------------------------------------- #
# Last model / aspect ratio
# --------------------------------------------------------------------------- #
def _normalize_model_name(model: str) -> str:
    name = (model or "").strip()
    if name.startswith("models/"):
        name = name[len("models/") :]
    return name


def get_last_model(default: str) -> str:
    state = load_app_state()
    model = state.get("last_model")
    if isinstance(model, str) and model.strip():
        return _normalize_model_name(model) or default
    return default


def save_last_model(model: str) -> None:
    model = _normalize_model_name(model)
    if not model:
        return
    update_state(last_model=model)


def get_last_aspect_ratio(allowed: Iterable[str], default: str) -> str:
    state = load_app_state()
    ar = state.get("last_aspect_ratio")
    if isinstance(ar, str) and ar in allowed:
        return ar
    return default


def save_last_aspect_ratio(
    aspect_ratio: str, allowed: Iterable[str], default: str
) -> None:
    ar = (aspect_ratio or "").strip()
    if ar not in allowed:
        ar = default
    update_state(last_aspect_ratio=ar)


def get_last_image_size(allowed: Iterable[str], default: str) -> str:
    state = load_app_state()
    size = state.get("last_image_size")
    if isinstance(size, str) and size in allowed:
        return size
    return default


def save_last_image_size(image_size: str, allowed: Iterable[str], default: str) -> None:
    size = (image_size or "").strip()
    if size not in allowed:
        size = default
    update_state(last_image_size=size)


def get_last_output_dir(default: str) -> str:
    state = load_app_state()
    output_dir = state.get("last_output_dir")
    if isinstance(output_dir, str) and output_dir.strip():
        return output_dir.strip()
    return default


def save_last_output_dir(output_dir: str) -> None:
    output_dir = (output_dir or "").strip()
    if not output_dir:
        return
    update_state(last_output_dir=output_dir)


def get_last_image_count(default: int, minimum: int = 1, maximum: int = 20) -> int:
    state = load_app_state()
    raw = state.get("last_image_count")
    try:
        count = int(raw)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, count))


def save_last_image_count(image_count: int) -> None:
    try:
        count = int(image_count)
    except (TypeError, ValueError):
        return
    update_state(last_image_count=count)


# --------------------------------------------------------------------------- #
# Prompt history
# --------------------------------------------------------------------------- #
def _clean_prompt_history(raw: Any) -> List[str]:
    if not isinstance(raw, list):
        return []
    cleaned: List[str] = []
    seen = set()
    for item in raw:
        if not isinstance(item, str):
            continue
        prompt = item.strip()
        if not prompt or prompt in seen:
            continue
        cleaned.append(prompt)
        seen.add(prompt)
        if len(cleaned) >= PROMPT_HISTORY_LIMIT:
            break
    return cleaned


def get_prompt_history() -> List[str]:
    state = load_app_state()
    return _clean_prompt_history(state.get(PROMPT_HISTORY_KEY, []))


def record_prompt_history(prompt: str) -> List[str]:
    normalized = (prompt or "").strip()
    if not normalized:
        return get_prompt_history()

    with _state_lock:
        state = _load_app_state_locked()
        history = _clean_prompt_history(state.get(PROMPT_HISTORY_KEY, []))
        history = [x for x in history if x != normalized]
        history.insert(0, normalized)
        history = history[:PROMPT_HISTORY_LIMIT]
        state[PROMPT_HISTORY_KEY] = history
        _write_app_state_locked(state)
        return history


# --------------------------------------------------------------------------- #
# Batch job history
# --------------------------------------------------------------------------- #
def normalize_batch_name(raw_name: str) -> str:
    name = (raw_name or "").strip()
    if not name:
        return ""
    if name.startswith("batches/"):
        return name
    return f"batches/{name}"


def _clean_batch_history(raw: Any) -> List[dict]:
    if not isinstance(raw, list):
        return []
    out: List[dict] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        ts = item.get("created_at")
        if not isinstance(ts, str):
            ts = ""
        out.append({"name": name.strip(), "created_at": ts})
    return out


def get_batch_job_history() -> List[dict]:
    state = load_app_state()
    return _clean_batch_history(state.get(BATCH_HISTORY_KEY, []))


def record_batch_job(job_name: str) -> None:
    job_name = normalize_batch_name(job_name)
    if not job_name:
        return
    with _state_lock:
        state = _load_app_state_locked()
        history = _clean_batch_history(state.get(BATCH_HISTORY_KEY, []))
        history = [x for x in history if x["name"] != job_name]
        iso = datetime.now().isoformat(timespec="seconds")
        history.insert(0, {"name": job_name, "created_at": iso})
        history = history[:BATCH_HISTORY_LIMIT]
        state[BATCH_HISTORY_KEY] = history
        _write_app_state_locked(state)


def format_batch_history_choice(entry: dict) -> str:
    ts = (entry.get("created_at") or "").replace("T", " ")
    name = entry.get("name") or ""
    return f"{ts}{BATCH_HISTORY_SEP}{name}"


def batch_history_dropdown_choices() -> List[str]:
    return [format_batch_history_choice(e) for e in get_batch_job_history()]


def parse_batch_history_choice(choice: Optional[str]) -> str:
    if not choice or not isinstance(choice, str):
        return ""
    if BATCH_HISTORY_SEP in choice:
        return choice.split(BATCH_HISTORY_SEP, 1)[1].strip()
    return choice.strip()


# --------------------------------------------------------------------------- #
# CSV records
# --------------------------------------------------------------------------- #
CSV_FIELDS = [
    "timestamp",
    "model",
    "prompt",
    "output_dir",
    "file_path",
    "file_name",
    "image_index",
    "saved_count",
    "requested_count",
    "parallel_mode",
    "parallel_workers",
    "reference_count",
    "aspect_ratio",
    "image_size",
    "provider",
    "request_elapsed_sec",
]

_OLD_CSV_FIELDS_13 = [
    "timestamp",
    "model",
    "prompt",
    "output_dir",
    "file_path",
    "file_name",
    "image_index",
    "saved_count",
    "requested_count",
    "parallel_mode",
    "parallel_workers",
    "reference_count",
    "request_elapsed_sec",
]
_OLD_CSV_FIELDS_14 = _OLD_CSV_FIELDS_13[:-1] + ["aspect_ratio", "request_elapsed_sec"]
_OLD_CSV_FIELDS_15 = _OLD_CSV_FIELDS_14[:-1] + ["image_size", "request_elapsed_sec"]

_csv_lock = threading.Lock()


def append_generation_records(
    *,
    timestamp: str,
    model: str,
    prompt: str,
    output_dir: str,
    saved_paths: List[str],
    requested_count: int,
    parallel_mode: bool,
    parallel_workers: int,
    reference_count: int,
    aspect_ratio: str,
    image_size: str,
    request_elapsed_sec: float,
    provider: str = "",
) -> None:
    if not saved_paths:
        return
    with _csv_lock:
        _migrate_generation_records_locked()
        has_header = os.path.exists(RECORDS_CSV)
        with open(RECORDS_CSV, "a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            if not has_header:
                writer.writeheader()
            saved_count = len(saved_paths)
            for idx, file_path in enumerate(saved_paths, start=1):
                writer.writerow(
                    {
                        "timestamp": timestamp,
                        "model": model,
                        "prompt": prompt,
                        "output_dir": output_dir,
                        "file_path": file_path,
                        "file_name": os.path.basename(file_path),
                        "image_index": idx,
                        "saved_count": saved_count,
                        "requested_count": requested_count,
                        "parallel_mode": "yes" if parallel_mode else "no",
                        "parallel_workers": parallel_workers,
                        "reference_count": reference_count,
                        "aspect_ratio": aspect_ratio,
                        "image_size": image_size,
                        "provider": provider,
                        "request_elapsed_sec": f"{request_elapsed_sec:.3f}",
                    }
                )


def _row_to_record(header: List[str], row: List[str]) -> dict:
    data: dict = {}
    if header == CSV_FIELDS and len(row) == len(CSV_FIELDS):
        data = dict(zip(CSV_FIELDS, row))
    elif len(row) == 13:
        data = dict(zip(_OLD_CSV_FIELDS_13, row))
    elif len(row) == 14 and "image_size" not in header:
        data = dict(zip(_OLD_CSV_FIELDS_14, row))
    elif len(row) == 15 and "provider" not in header:
        data = dict(zip(_OLD_CSV_FIELDS_15, row))
    else:
        data = dict(zip(header, row))
    return {field: data.get(field, "") for field in CSV_FIELDS}


def _migrate_generation_records_locked() -> None:
    if not os.path.exists(RECORDS_CSV):
        return
    with open(RECORDS_CSV, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        return
    header = rows[0]
    needs_rewrite = header != CSV_FIELDS or any(
        len(row) != len(CSV_FIELDS) for row in rows[1:]
    )
    if not needs_rewrite:
        return
    tmp_path = RECORDS_CSV + ".tmp"
    with open(tmp_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows[1:]:
            if not row:
                continue
            writer.writerow(_row_to_record(header, row))
    os.replace(tmp_path, RECORDS_CSV)
