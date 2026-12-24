"""Published list prices used to estimate per-image or per-token cost.

These are catalog prices, not invoices. Actual bills can differ with prompt
length, reference images, retries, batch discounts, and provider changes.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

# Gemini image output, USD per generated image. Source: Google AI Studio pricing.
GEMINI_IMAGE_COST: Dict[str, Dict[str, float]] = {
    "gemini-nano-banana-3": {"1K": 0.0336, "2K": 0.0504, "4K": 0.113, "8K": 0.3402},
    "gemini-nano-banana-2.1": {"1K": 0.0336, "2K": 0.0504, "4K": 0.113},
    "gemini-3.1-flash-image": {"0.5K": 0.045, "1K": 0.067, "2K": 0.101, "4K": 0.151},
    "gemini-3.1-flash-lite-image": {"1K": 0.0336},
    "gemini-3-pro-image": {"1K": 0.134, "2K": 0.134, "4K": 0.24},
    "gemini-2.5-flash-image": {"1K": 0.039},
}

# OpenAI GPT Image, estimated USD per 1024x1024 output image.
# Source: OpenAI image generation guide / public 2026 rate cards.
OPENAI_IMAGE_COST_1024: Dict[str, Dict[str, float]] = {
    "gpt-image-2.6-flare": {
        "low": 0.025,
        "medium": 0.043,
        "high": 0.053,
        "xhigh": 0.094,
        "max": 0.211,
    },
    "gpt-image-2.6-sunburst": {
        "low": 0.025,
        "medium": 0.043,
        "high": 0.053,
        "xhigh": 0.094,
        "max": 0.211,
    },
    "gpt-image-2.5-flare": {
        "low": 0.006,
        "medium": 0.013,
        "high": 0.053,
        "xhigh": 0.094,
        "max": 0.211,
    },
    "gpt-image-2.5-sunburst": {
        "low": 0.006,
        "medium": 0.013,
        "high": 0.053,
        "xhigh": 0.094,
        "max": 0.211,
    },
    "gpt-image-2": {"low": 0.006, "medium": 0.053, "high": 0.211},
}

# Claude text models, USD per 1M tokens (input, output).
CLAUDE_TOKEN_COST: Dict[str, Tuple[float, float]] = {
    "claude-fable-5-2": (8.0, 40.0),
    "claude-opus-5-6": (4.0, 20.0),
    "claude-sonnet-5-6": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-4-5": (1.0, 5.0),
}


def _gemini_size_key(image_size: str) -> str:
    size = (image_size or "").strip().upper()
    if size in {"1K", "2K", "4K", "8K"}:
        return size
    return "1K"


def openai_quality_for_size(image_size: str) -> str:
    size = (image_size or "").strip().upper()
    if size == "4K":
        return "high"
    if size == "2K":
        return "high"
    return "medium"


def estimate_gemini_image_cost(model: str, image_size: str = "") -> Optional[float]:
    table = GEMINI_IMAGE_COST.get(model)
    if not table:
        # preview suffix or models/ prefix
        for key, prices in GEMINI_IMAGE_COST.items():
            if key in model:
                table = prices
                break
    if not table:
        return None
    size = _gemini_size_key(image_size)
    if size in table:
        return table[size]
    if "1K" in table:
        return table["1K"]
    return next(iter(table.values()), None)


def estimate_openai_image_cost(model: str, image_size: str = "") -> Optional[float]:
    table = OPENAI_IMAGE_COST_1024.get(model)
    if not table:
        for key, prices in OPENAI_IMAGE_COST_1024.items():
            if key in model:
                table = prices
                break
    if not table:
        return None
    quality = openai_quality_for_size(image_size)
    cost = table.get(quality) or table.get("medium") or next(iter(table.values()), None)
    if cost is None:
        return None
    size = (image_size or "").strip().upper()
    if size == "2K":
        return round(cost * 2.0, 4)
    if size == "4K":
        return round(cost * 2.0, 4)
    return cost


def format_usd(amount: Optional[float]) -> str:
    if amount is None:
        return "价格未知"
    if amount >= 0.1:
        return f"约 ${amount:.3f}/张"
    return f"约 ${amount:.4f}/张"


def format_claude_cost(model: str) -> str:
    prices = CLAUDE_TOKEN_COST.get(model)
    if not prices:
        for key, value in CLAUDE_TOKEN_COST.items():
            if key in model:
                prices = value
                break
    if not prices:
        return "按 token 计费，不能直接出图"
    inp, out = prices
    return f"${inp:g}/${out:g} 每百万 token，不能直接出图"


def cost_label(provider: str, model: str, image_size: str = "") -> str:
    if provider == "gemini":
        return format_usd(estimate_gemini_image_cost(model, image_size))
    if provider == "openai":
        return format_usd(estimate_openai_image_cost(model, image_size))
    if provider == "claude":
        return format_claude_cost(model)
    return "价格未知"


def estimate_run_cost(
    provider: str, model: str, image_count: int, image_size: str = ""
) -> Optional[float]:
    if provider == "gemini":
        unit = estimate_gemini_image_cost(model, image_size)
    elif provider == "openai":
        unit = estimate_openai_image_cost(model, image_size)
    else:
        return None
    if unit is None:
        return None
    return unit * max(int(image_count), 0)
