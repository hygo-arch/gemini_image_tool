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
def get_last_model(default: str) -> str:
    state = load_app_state()
    model = state.get("last_model")
    if isinstance(model, str) and model.strip():
        return model.strip()
    return default


def save_last_model(model: str) -> None:
    model = (model or "").strip()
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
    "request_elapsed_sec",
]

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
    request_elapsed_sec: float,
) -> None:
    if not saved_paths:
        return
    with _csv_lock:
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
                        "request_elapsed_sec": f"{request_elapsed_sec:.3f}",
                    }
                )
