"""OpenAI GPT Image helpers: list image models and generate/edit one image."""

from __future__ import annotations

import base64
import io
import time
from typing import Any, List, Optional, Tuple

from PIL import Image
from openai import OpenAI

import gemini_api as gapi
import pricing

DEFAULT_MODEL = "gpt-image-2.6-flare"
RECOMMENDED_MODELS: List[str] = [
    "gpt-image-2.6-flare",
    "gpt-image-2.6-sunburst",
    "gpt-image-2.5-flare",
    "gpt-image-2.5-sunburst",
    "gpt-image-2",
]


def make_client(api_key: str) -> OpenAI:
    return OpenAI(api_key=api_key.strip())


def list_image_models(api_key: str) -> List[str]:
    client = make_client(api_key)
    names: List[str] = []
    for model in client.models.list():
        name = getattr(model, "id", "") or ""
        if "image" in name.lower() or name.startswith("gpt-image"):
            names.append(name)
    if not names:
        return list(RECOMMENDED_MODELS)
    ordered = [name for name in RECOMMENDED_MODELS if name in names]
    ordered.extend(name for name in names if name not in ordered)
    return ordered


def _size_for(aspect_ratio: str, image_size: str) -> str:
    ratio = (aspect_ratio or "").strip() or "1:1"
    size = (image_size or "").strip().upper()
    long_edge = 1024
    if size == "2K":
        long_edge = 2048
    elif size == "4K":
        long_edge = 3840

    mapping = {
        "1:1": (1, 1),
        "3:2": (3, 2),
        "2:3": (2, 3),
        "4:3": (4, 3),
        "3:4": (3, 4),
        "4:5": (4, 5),
        "5:4": (5, 4),
        "16:9": (16, 9),
        "9:16": (9, 16),
        "21:9": (21, 9),
    }
    w_ratio, h_ratio = mapping.get(ratio, (1, 1))
    if w_ratio >= h_ratio:
        width = long_edge
        height = int(round(long_edge * h_ratio / w_ratio))
    else:
        height = long_edge
        width = int(round(long_edge * w_ratio / h_ratio))
    width = max(16, width - (width % 16))
    height = max(16, height - (height % 16))
    # Stay inside OpenAI pixel bounds.
    while width * height > 8_294_400:
        width = max(16, width - 16)
        height = max(16, height - 16)
    while width * height < 655_360:
        width += 16
        height += 16
    return f"{width}x{height}"


def _decode_image(b64_json: str) -> Image.Image:
    raw = base64.b64decode(b64_json)
    image = Image.open(io.BytesIO(raw))
    return image.copy()


def generate_one(
    client: OpenAI,
    model: str,
    prompt: str,
    refs: List[Tuple[bytes, str]],
    aspect_ratio: str,
    image_size: str = "",
) -> Tuple[Optional[Image.Image], str, Optional[str]]:
    last_error: Optional[str] = None
    model = (model or "").strip() or DEFAULT_MODEL
    size = _size_for(aspect_ratio, image_size)
    quality = pricing.openai_quality_for_size(image_size)

    for attempt in range(gapi.MAX_RETRY + 1):
        files: List[Any] = []
        try:
            if refs:
                for idx, (img_bytes, mime_type) in enumerate(refs, start=1):
                    bio = io.BytesIO(img_bytes)
                    ext = "png" if "png" in mime_type else "jpg"
                    bio.name = f"ref_{idx}.{ext}"
                    files.append(bio)
                result = client.images.edit(
                    model=model,
                    image=files if len(files) > 1 else files[0],
                    prompt=prompt,
                    size=size,
                    quality=quality,
                )
            else:
                result = client.images.generate(
                    model=model,
                    prompt=prompt,
                    size=size,
                    quality=quality,
                )
            data = getattr(result, "data", None) or []
            if data and getattr(data[0], "b64_json", None):
                return _decode_image(data[0].b64_json), "", None
            last_error = f"响应未包含图片（尝试 {attempt + 1}/{gapi.MAX_RETRY + 1}）"
        except Exception as e:
            last_error = f"{type(e).__name__}: {e}"
            if not gapi.is_retryable_error(e):
                return None, "", last_error
        finally:
            for item in files:
                try:
                    item.close()
                except Exception:
                    pass

        if attempt < gapi.MAX_RETRY:
            time.sleep(gapi._retry_delay(attempt))

    return None, "", last_error
