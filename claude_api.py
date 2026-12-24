"""Claude / Anthropic helpers.

Claude can list models and read images, but it does not offer a native
photo/illustration generation endpoint. This module detects the key, lists
models, and refuses image generation with a clear error.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import httpx
from PIL import Image

MODELS_URL = "https://api.anthropic.com/v1/models"
ANTHROPIC_VERSION = "2023-06-01"


def list_models(api_key: str) -> List[str]:
    headers = {
        "x-api-key": api_key.strip(),
        "anthropic-version": ANTHROPIC_VERSION,
    }
    names: List[str] = []
    after_id: Optional[str] = None
    with httpx.Client(timeout=30.0) as client:
        while True:
            params = {"limit": 100}
            if after_id:
                params["after_id"] = after_id
            response = client.get(MODELS_URL, headers=headers, params=params)
            response.raise_for_status()
            payload = response.json()
            for item in payload.get("data", []) or []:
                model_id = item.get("id")
                if isinstance(model_id, str) and model_id:
                    names.append(model_id)
            if not payload.get("has_more"):
                break
            after_id = payload.get("last_id")
            if not isinstance(after_id, str) or not after_id:
                break
    # unique, keep API order
    seen = set()
    ordered: List[str] = []
    for name in names:
        if name in seen:
            continue
        seen.add(name)
        ordered.append(name)
    return ordered


def generate_one(
    api_key: str,
    model: str,
    prompt: str,
    refs: list,
    aspect_ratio: str,
    image_size: str = "",
) -> Tuple[Optional[Image.Image], str, Optional[str]]:
    return (
        None,
        "",
        "Claude API 目前不能直接生成照片或插画。请改用 Gemini 或 ChatGPT 的 API Key。",
    )
