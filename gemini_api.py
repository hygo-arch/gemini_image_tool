"""Thin wrappers around google-genai for single-image generation and batch jobs.

All network I/O lives here; UI / state concerns live elsewhere. Each single-image
call has built-in retry with exponential backoff so a transient failure does not
kill the whole parallel batch. Client errors (bad key, unknown model, invalid
arguments) fail immediately instead of wasting retries.
"""

from __future__ import annotations

import io
import mimetypes
import os
import random
import time
from datetime import datetime
from typing import Any, List, Optional, Tuple

from PIL import Image
from google import genai
from google.genai import types


DEFAULT_MODEL = "gemini-3.1-flash-image"
GENERATED_PREFIX = "gemini_"
GENERATED_PREFIXES = ("gemini_", "openai_", "claude_")
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")

ASPECT_RATIO_AUTO = "自动（模型默认）"
ASPECT_RATIO_OPTIONS: List[str] = [
    ASPECT_RATIO_AUTO,
    "1:1",
    "2:3",
    "3:2",
    "3:4",
    "4:3",
    "4:5",
    "5:4",
    "9:16",
    "16:9",
    "21:9",
    "1:4",
    "4:1",
    "1:8",
    "8:1",
]

IMAGE_SIZE_AUTO = "自动（模型默认）"
IMAGE_SIZE_OPTIONS: List[str] = [
    IMAGE_SIZE_AUTO,
    "1K",
    "2K",
    "4K",
]

RECOMMENDED_MODELS: List[str] = [
    "gemini-3.1-flash-image",
    "gemini-nano-banana-3",
    "gemini-nano-banana-2.1",
    "gemini-3-pro-image",
    "gemini-3.1-flash-lite-image",
    "gemini-2.5-flash-image",
]

# 每张图最多重试 N 次（总尝试次数 = 1 + MAX_RETRY）
MAX_RETRY = 2
RETRY_BACKOFF_SEC = 1.5

_NON_RETRYABLE_STATUS = {400, 401, 403, 404}
_NON_RETRYABLE_FINISH = {
    "SAFETY",
    "BLOCKLIST",
    "PROHIBITED_CONTENT",
    "IMAGE_SAFETY",
    "RECITATION",
    "SPII",
}


# --------------------------------------------------------------------------- #
# Client / model names
# --------------------------------------------------------------------------- #
def normalize_model_name(model: str, default: str = DEFAULT_MODEL) -> str:
    name = (model or "").strip()
    if name.startswith("models/"):
        name = name[len("models/") :]
    return name or default


def make_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key.strip())


# --------------------------------------------------------------------------- #
# Reference image loading
# --------------------------------------------------------------------------- #
def guess_image_mime(file_path: str) -> str:
    mime, _ = mimetypes.guess_type(file_path)
    if mime and mime.startswith("image/"):
        return mime
    return "image/png"


def _coerce_to_path(item: Any) -> Optional[str]:
    if item is None:
        return None
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        for key in ("name", "path"):
            val = item.get(key)
            if isinstance(val, str):
                return val
        return None
    name = getattr(item, "name", None)
    if isinstance(name, str):
        return name
    return None


def load_reference_images(
    reference_images: Optional[List[Any]],
) -> Tuple[List[Tuple[bytes, str]], List[str]]:
    loaded: List[Tuple[bytes, str]] = []
    warnings: List[str] = []
    for item in reference_images or []:
        image_path = _coerce_to_path(item)
        if not image_path:
            warnings.append("有一张参考图无法识别路径，已跳过。")
            continue
        if not os.path.isfile(image_path):
            warnings.append(f"参考图不存在，已跳过：`{image_path}`")
            continue
        try:
            with open(image_path, "rb") as f:
                img_bytes = f.read()
        except Exception as e:
            warnings.append(f"参考图读取失败，已跳过：`{image_path}`（{e}）")
            continue
        if not img_bytes:
            warnings.append(f"参考图是空文件，已跳过：`{image_path}`")
            continue
        loaded.append((img_bytes, guess_image_mime(image_path)))
    return loaded, warnings


# --------------------------------------------------------------------------- #
# Response extraction
# --------------------------------------------------------------------------- #
def _iter_parts(response: Any):
    candidates = getattr(response, "candidates", []) or []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        if not content:
            continue
        for part in getattr(content, "parts", []) or []:
            if getattr(part, "thought", False):
                continue
            yield part


def extract_generated_images(response: Any) -> List[Image.Image]:
    images: List[Image.Image] = []
    for part in _iter_parts(response):
        inline_data = getattr(part, "inline_data", None)
        if not inline_data or not getattr(inline_data, "data", None):
            continue
        try:
            image = Image.open(io.BytesIO(inline_data.data))
            images.append(image.copy())
        except Exception:
            # 跳过损坏的 payload，不让整个批次死掉
            continue
    return images


def extract_text(response: Any) -> str:
    """Pull text from response without triggering the SDK's
    "non-text parts in response" warning that ``response.text`` emits when
    the same response also contains ``inline_data``/``thought_signature``.
    """
    chunks: List[str] = []
    for part in _iter_parts(response):
        text = getattr(part, "text", None)
        if isinstance(text, str) and text:
            chunks.append(text)
    return "\n".join(chunks)


def finish_reason(response: Any) -> str:
    candidates = getattr(response, "candidates", []) or []
    if not candidates:
        return ""
    reason = getattr(candidates[0], "finish_reason", None)
    if reason is None:
        return ""
    text = str(reason)
    if "." in text:
        text = text.rsplit(".", 1)[-1]
    return text.upper()


# --------------------------------------------------------------------------- #
# Request building
# --------------------------------------------------------------------------- #
def _build_parts(prompt: str, refs: List[Tuple[bytes, str]]) -> list:
    parts = [types.Part.from_text(text=prompt.strip())]
    for img_bytes, mime_type in refs:
        parts.append(types.Part.from_bytes(data=img_bytes, mime_type=mime_type))
    return parts


def resolve_aspect_ratio(choice: str) -> Tuple[str, str]:
    """Return ``(normalized_choice, api_value)``. Empty api_value means auto."""
    normalized = (choice or "").strip()
    if normalized not in ASPECT_RATIO_OPTIONS:
        normalized = ASPECT_RATIO_AUTO
    value = "" if normalized == ASPECT_RATIO_AUTO else normalized
    return normalized, value


def resolve_image_size(choice: str) -> Tuple[str, str]:
    """Return ``(normalized_choice, api_value)``. Empty api_value means auto."""
    normalized = (choice or "").strip()
    if normalized not in IMAGE_SIZE_OPTIONS:
        normalized = IMAGE_SIZE_AUTO
    value = "" if normalized == IMAGE_SIZE_AUTO else normalized
    return normalized, value


def _build_config(aspect_ratio: str, image_size: str = "") -> types.GenerateContentConfig:
    kwargs: dict = {"response_modalities": ["IMAGE", "TEXT"]}
    image_kwargs: dict = {}
    if aspect_ratio:
        image_kwargs["aspect_ratio"] = aspect_ratio
    if image_size:
        image_kwargs["image_size"] = image_size
    if image_kwargs:
        kwargs["image_config"] = types.ImageConfig(**image_kwargs)
    return types.GenerateContentConfig(**kwargs)


# --------------------------------------------------------------------------- #
# Retry helpers
# --------------------------------------------------------------------------- #
def status_code_of(exc: BaseException) -> Optional[int]:
    for attr in ("status_code", "code", "status"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
        if isinstance(val, str) and val.isdigit():
            return int(val)
    return None


def is_retryable_error(exc: BaseException) -> bool:
    status = status_code_of(exc)
    if status in _NON_RETRYABLE_STATUS:
        return False
    msg = str(exc).lower()
    needles = (
        "api key not valid",
        "invalid api key",
        "unauthenticated",
        "permission denied",
        "not found",
        "invalid_argument",
        "invalid argument",
    )
    if status is None and any(n in msg for n in needles):
        return False
    return True


def _retry_delay(attempt: int) -> float:
    return RETRY_BACKOFF_SEC * (2 ** attempt) + random.uniform(0, 0.4)


# --------------------------------------------------------------------------- #
# Single-image generation with retry
# --------------------------------------------------------------------------- #
def generate_one(
    client: genai.Client,
    model: str,
    prompt: str,
    refs: List[Tuple[bytes, str]],
    aspect_ratio: str,
    image_size: str = "",
) -> Tuple[Optional[Image.Image], str, Optional[str]]:
    """Generate a single image.

    Returns ``(image, text, error)``. ``error`` is ``None`` on success and a
    short human-readable message (incl. exception type for known failures)
    otherwise. A successful empty response (no image returned) is treated as
    a retryable error unless the finish reason is a safety/block outcome.
    """
    last_error: Optional[str] = None
    model = normalize_model_name(model)
    for attempt in range(MAX_RETRY + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=[
                    types.Content(role="user", parts=_build_parts(prompt, refs))
                ],
                config=_build_config(aspect_ratio, image_size),
            )
            images = extract_generated_images(response)
            text = extract_text(response)
            if images:
                return images[0], text, None
            reason = finish_reason(response)
            last_error = f"响应未包含图片（尝试 {attempt + 1}/{MAX_RETRY + 1}）"
            if reason:
                last_error += f"，finish_reason={reason}"
            if text:
                last_error += f"：{text.strip()[:200]}"
            if reason in _NON_RETRYABLE_FINISH:
                return None, text, last_error
        except Exception as e:  # pragma: no cover - network/SDK errors
            last_error = f"{type(e).__name__}: {e}"
            if not is_retryable_error(e):
                return None, "", last_error

        if attempt < MAX_RETRY:
            time.sleep(_retry_delay(attempt))

    return None, "", last_error


# --------------------------------------------------------------------------- #
# List models
# --------------------------------------------------------------------------- #
def list_available_models(api_key: str) -> str:
    if not api_key or not api_key.strip():
        return "请先输入 Gemini API Key。"

    try:
        client = make_client(api_key)
        models = list(client.models.list())
    except Exception as e:
        return f"查询失败：{e}"

    candidates: List[str] = []
    for m in models:
        name = normalize_model_name(getattr(m, "name", "") or "", default="")
        if not name:
            continue
        methods = (
            getattr(m, "supported_actions", None)
            or getattr(m, "supportedGenerationMethods", None)
            or []
        )
        method_text = ",".join(str(x) for x in methods)
        if not method_text or "generateContent" in method_text:
            candidates.append(name)

    # Keep unique order
    seen = set()
    unique: List[str] = []
    for name in candidates:
        if name in seen:
            continue
        seen.add(name)
        unique.append(name)

    if not unique:
        return "没有查询到可用模型。"

    preferred = [
        n
        for n in unique
        if any(token in n.lower() for token in ("image", "nano-banana", "vision"))
    ]
    others = [n for n in unique if n not in preferred]

    lines: List[str] = []
    if preferred:
        lines.append("可优先尝试（图像相关）：")
        lines.extend(f"- `{n}`" for n in preferred[:30])
        lines.append("")
    lines.append("其他支持 generateContent 的模型：")
    lines.extend(f"- `{n}`" for n in others[:50])
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Image saving / deleting
# --------------------------------------------------------------------------- #
def make_timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]


def save_single_image(
    image: Image.Image,
    save_dir: str,
    timestamp: str,
    index: int,
    prefix: str = GENERATED_PREFIX,
) -> Optional[str]:
    file_path = os.path.join(
        save_dir, f"{prefix}{timestamp}_{index:02d}.png"
    )
    try:
        image.save(file_path, format="PNG")
        return file_path
    except Exception:
        return None


def save_generated_images(
    generated_images: List[Image.Image],
    save_dir: str,
    image_count: int,
    timestamp: Optional[str] = None,
    prefix: str = GENERATED_PREFIX,
) -> Tuple[str, List[str]]:
    generated_images = generated_images[:image_count]
    if not timestamp:
        timestamp = make_timestamp()
    saved_paths: List[str] = []
    for i, image in enumerate(generated_images, start=1):
        path = save_single_image(image, save_dir, timestamp, i, prefix=prefix)
        if path:
            saved_paths.append(path)
    return timestamp, saved_paths


def delete_generated_images(
    output_dir: str,
    confirm_delete: bool,
) -> Tuple[List[str], str]:
    if not confirm_delete:
        return [], "请先勾选确认后再删除。"

    save_dir = (output_dir or "").strip() or "generated_images"
    save_dir = os.path.abspath(os.path.expanduser(save_dir))
    if not os.path.exists(save_dir):
        return [], f"目录不存在：`{save_dir}`"

    deleted = 0
    errors = 0
    for name in os.listdir(save_dir):
        full_path = os.path.join(save_dir, name)
        if not os.path.isfile(full_path):
            continue
        if not name.lower().endswith(IMAGE_EXTS):
            continue
        if not name.startswith(GENERATED_PREFIXES):
            continue
        try:
            os.remove(full_path)
            deleted += 1
        except Exception:
            errors += 1

    msg = f"已删除 {deleted} 张生成图片（目录：`{save_dir}`）。"
    if errors:
        msg += f"\n\n注意：{errors} 张删除失败（可能被占用或权限不足）。"
    return [], msg


# --------------------------------------------------------------------------- #
# Batch
# --------------------------------------------------------------------------- #
def create_batch_job(
    client: genai.Client,
    model: str,
    prompt: str,
    refs: List[Tuple[bytes, str]],
    aspect_ratio: str,
    image_count: int,
    image_size: str = "",
) -> Any:
    parts = _build_parts(prompt, refs)
    inline_requests: List[types.InlinedRequest] = []
    for idx in range(image_count):
        inline_requests.append(
            types.InlinedRequest(
                contents=[types.Content(role="user", parts=parts)],
                metadata={"index": str(idx + 1)},
                config=_build_config(aspect_ratio, image_size),
            )
        )
    return client.batches.create(
        model=normalize_model_name(model),
        src=inline_requests,
        config=types.CreateBatchJobConfig(
            display_name=f"image_batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        ),
    )


def collect_batch_outputs(
    batch_job: Any,
) -> Tuple[List[Image.Image], List[str], List[str]]:
    generated_images: List[Image.Image] = []
    text_outputs: List[str] = []
    errors: List[str] = []
    inlined_responses = (
        getattr(getattr(batch_job, "dest", None), "inlined_responses", None) or []
    )
    for idx, item in enumerate(inlined_responses, start=1):
        metadata = getattr(item, "metadata", None) or {}
        slot = metadata.get("index") if isinstance(metadata, dict) else None
        label = f"#{slot or idx}"
        error = getattr(item, "error", None)
        if error:
            errors.append(f"{label}: {error}")
            continue
        response = getattr(item, "response", None)
        if not response:
            errors.append(f"{label}: Batch 条目没有返回结果")
            continue
        images = extract_generated_images(response)
        if not images:
            reason = finish_reason(response)
            msg = f"{label}: 未返回图片"
            if reason:
                msg += f"（{reason}）"
            errors.append(msg)
            continue
        generated_images.extend(images)
        txt = extract_text(response)
        if txt:
            text_outputs.append(txt)
    return generated_images, text_outputs, errors


def get_batch_state(batch_job: Any) -> str:
    return str(getattr(batch_job, "state", "")).upper()
