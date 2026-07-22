"""Thin wrappers around google-genai for single-image generation and batch jobs.

All network I/O lives here; UI / state concerns live elsewhere. Each single-image
call has built-in retry with exponential backoff so a transient failure does not
kill the whole parallel batch.
"""

from __future__ import annotations

import io
import mimetypes
import os
import time
from datetime import datetime
from typing import Any, List, Optional, Tuple

from PIL import Image
from google import genai
from google.genai import types


DEFAULT_MODEL = "gemini-2.0-flash-preview-image-generation"
GENERATED_PREFIX = "gemini_"
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")

ASPECT_RATIO_AUTO = "自动（模型默认）"
ASPECT_RATIO_OPTIONS: List[str] = [
    ASPECT_RATIO_AUTO,
    "1:1",
    "2:3",
    "3:2",
    "3:4",
    "4:3",
    "9:16",
    "16:9",
    "21:9",
]

# 每张图最多重试 N 次（总尝试次数 = 1 + MAX_RETRY）
MAX_RETRY = 2
RETRY_BACKOFF_SEC = 1.5


# --------------------------------------------------------------------------- #
# Client
# --------------------------------------------------------------------------- #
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
) -> List[Tuple[bytes, str]]:
    loaded: List[Tuple[bytes, str]] = []
    for item in reference_images or []:
        image_path = _coerce_to_path(item)
        if not image_path or not os.path.isfile(image_path):
            continue
        try:
            with open(image_path, "rb") as f:
                img_bytes = f.read()
        except Exception:
            continue
        loaded.append((img_bytes, guess_image_mime(image_path)))
    return loaded


# --------------------------------------------------------------------------- #
# Response extraction
# --------------------------------------------------------------------------- #
def extract_generated_images(response: Any) -> List[Image.Image]:
    images: List[Image.Image] = []
    candidates = getattr(response, "candidates", []) or []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        if not content:
            continue
        for part in getattr(content, "parts", []) or []:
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
    candidates = getattr(response, "candidates", []) or []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        if not content:
            continue
        for part in getattr(content, "parts", []) or []:
            text = getattr(part, "text", None)
            if isinstance(text, str) and text:
                chunks.append(text)
    return "\n".join(chunks)


# --------------------------------------------------------------------------- #
# Request building
# --------------------------------------------------------------------------- #
def _build_parts(prompt: str, refs: List[Tuple[bytes, str]]) -> list:
    parts = [types.Part.from_text(text=prompt.strip())]
    for img_bytes, mime_type in refs:
        parts.append(types.Part.from_bytes(data=img_bytes, mime_type=mime_type))
    return parts


def _build_config(aspect_ratio: str) -> types.GenerateContentConfig:
    kwargs: dict = {"response_modalities": ["IMAGE", "TEXT"]}
    if aspect_ratio:
        kwargs["image_config"] = types.ImageConfig(aspect_ratio=aspect_ratio)
    return types.GenerateContentConfig(**kwargs)


# --------------------------------------------------------------------------- #
# Single-image generation with retry
# --------------------------------------------------------------------------- #
def generate_one(
    client: genai.Client,
    model: str,
    prompt: str,
    refs: List[Tuple[bytes, str]],
    aspect_ratio: str,
) -> Tuple[Optional[Image.Image], str, Optional[str]]:
    """Generate a single image.

    Returns ``(image, text, error)``. ``error`` is ``None`` on success and a
    short human-readable message (incl. exception type for known failures)
    otherwise. A successful empty response (no image returned) is treated as
    a retryable error.
    """
    last_error: Optional[str] = None
    for attempt in range(MAX_RETRY + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=[
                    types.Content(role="user", parts=_build_parts(prompt, refs))
                ],
                config=_build_config(aspect_ratio),
            )
            images = extract_generated_images(response)
            text = extract_text(response)
            if images:
                return images[0], text, None
            last_error = f"响应未包含图片（尝试 {attempt + 1}/{MAX_RETRY + 1}）"
            if text:
                last_error += f"：{text.strip()[:200]}"
        except Exception as e:  # pragma: no cover - network/SDK errors
            last_error = f"{type(e).__name__}: {e}"

        if attempt < MAX_RETRY:
            time.sleep(RETRY_BACKOFF_SEC * (attempt + 1))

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
        name = getattr(m, "name", "") or ""
        methods = (
            getattr(m, "supported_actions", None)
            or getattr(m, "supportedGenerationMethods", None)
            or []
        )
        method_text = ",".join(str(x) for x in methods)
        if "generateContent" in method_text:
            candidates.append(name)

    if not candidates:
        return "没有查询到支持 generateContent 的模型。"

    preferred = [n for n in candidates if "image" in n.lower() or "vision" in n.lower()]
    others = [n for n in candidates if n not in preferred]

    lines: List[str] = []
    if preferred:
        lines.append("可优先尝试（图像相关）：")
        lines.extend(f"- `{n}`" for n in preferred[:20])
        lines.append("")
    lines.append("其他支持 generateContent 的模型：")
    lines.extend(f"- `{n}`" for n in others[:50])
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Image saving / deleting
# --------------------------------------------------------------------------- #
def save_single_image(
    image: Image.Image,
    save_dir: str,
    timestamp: str,
    index: int,
) -> Optional[str]:
    file_path = os.path.join(
        save_dir, f"{GENERATED_PREFIX}{timestamp}_{index:02d}.png"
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
) -> Tuple[str, List[str]]:
    generated_images = generated_images[:image_count]
    if not timestamp:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    saved_paths: List[str] = []
    for i, image in enumerate(generated_images, start=1):
        path = save_single_image(image, save_dir, timestamp, i)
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
        if not name.startswith(GENERATED_PREFIX):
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
) -> Any:
    parts = _build_parts(prompt, refs)
    inline_requests: List[types.InlinedRequest] = []
    for idx in range(image_count):
        inline_requests.append(
            types.InlinedRequest(
                contents=[types.Content(role="user", parts=parts)],
                metadata={"index": str(idx + 1)},
                config=_build_config(aspect_ratio),
            )
        )
    return client.batches.create(
        model=model,
        src=inline_requests,
        config=types.CreateBatchJobConfig(
            display_name=f"image_batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        ),
    )


def collect_batch_outputs(batch_job: Any) -> Tuple[List[Image.Image], List[str]]:
    generated_images: List[Image.Image] = []
    text_outputs: List[str] = []
    inlined_responses = (
        getattr(getattr(batch_job, "dest", None), "inlined_responses", None) or []
    )
    for item in inlined_responses:
        response = getattr(item, "response", None)
        if not response:
            continue
        generated_images.extend(extract_generated_images(response))
        txt = extract_text(response)
        if txt:
            text_outputs.append(txt)
    return generated_images, text_outputs


def get_batch_state(batch_job: Any) -> str:
    return str(getattr(batch_job, "state", "")).upper()
