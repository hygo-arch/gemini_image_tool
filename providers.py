"""Detect Gemini / OpenAI / Claude keys and dispatch image generation."""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

from PIL import Image

import claude_api
import gemini_api as gapi
import openai_image
import pricing

PROVIDER_GEMINI = "gemini"
PROVIDER_OPENAI = "openai"
PROVIDER_CLAUDE = "claude"

PROVIDER_LABELS = {
    PROVIDER_GEMINI: "Gemini",
    PROVIDER_OPENAI: "ChatGPT / OpenAI",
    PROVIDER_CLAUDE: "Claude",
}


def detect_provider_by_prefix(api_key: str) -> Optional[str]:
    key = (api_key or "").strip()
    if not key:
        return None
    if key.startswith("sk-ant-"):
        return PROVIDER_CLAUDE
    if key.startswith(("sk-proj-", "sk-svcacct-", "sk-admin-", "sk-")):
        return PROVIDER_OPENAI
    if key.startswith("AIza") or key.startswith("AQ."):
        return PROVIDER_GEMINI
    return None


def _probe_provider(api_key: str) -> Optional[str]:
    probes = (
        (PROVIDER_GEMINI, lambda: gapi.make_client(api_key).models.list()),
        (PROVIDER_OPENAI, lambda: openai_image.make_client(api_key).models.list()),
        (PROVIDER_CLAUDE, lambda: claude_api.list_models(api_key)),
    )
    for provider, fn in probes:
        try:
            result = fn()
            # Force evaluation for lazy iterators.
            list(result) if not isinstance(result, list) else result
            return provider
        except Exception:
            continue
    return None


def detect_provider(api_key: str, probe: bool = True) -> Optional[str]:
    provider = detect_provider_by_prefix(api_key)
    if provider:
        return provider
    if probe and (api_key or "").strip():
        return _probe_provider(api_key)
    return None


def default_model_for(provider: str) -> str:
    if provider == PROVIDER_OPENAI:
        return openai_image.DEFAULT_MODEL
    if provider == PROVIDER_CLAUDE:
        return "claude-sonnet-5-6"
    return gapi.DEFAULT_MODEL


def _short_error(exc: Exception) -> str:
    text = str(exc)
    lowered = text.lower()
    if "api_key_invalid" in lowered or "api key not valid" in lowered:
        return "API Key 无效"
    if "incorrect api key" in lowered or "unauthorized" in lowered or "401" in text:
        return "API Key 无效或没有权限"
    first = text.splitlines()[0].strip()
    return first[:160] or type(exc).__name__


def fallback_models(provider: str) -> List[str]:
    if provider == PROVIDER_OPENAI:
        return list(openai_image.RECOMMENDED_MODELS)
    if provider == PROVIDER_CLAUDE:
        return [
            "claude-sonnet-5-6",
            "claude-opus-5-6",
            "claude-haiku-5-5",
            "claude-sonnet-5-5",
        ]
    return list(gapi.RECOMMENDED_MODELS)


def _clean_model_name(name: str) -> str:
    cleaned = (name or "").strip()
    if "/models/" in cleaned:
        cleaned = cleaned.rsplit("/models/", 1)[-1]
    return gapi.normalize_model_name(cleaned, default="")


def _unique(names: List[str]) -> List[str]:
    seen = set()
    ordered: List[str] = []
    for name in names:
        if not name or name in seen:
            continue
        seen.add(name)
        ordered.append(name)
    return ordered


def _prefer_known(provider: str, models: List[str]) -> List[str]:
    preferred = [name for name in fallback_models(provider) if name in models]
    rest = [name for name in models if name not in preferred]
    return preferred + rest


def list_models(api_key: str) -> Tuple[Optional[str], List[str], str]:
    """Return ``(provider, model_ids, error)``."""
    key = (api_key or "").strip()
    if not key:
        return None, [], "请先输入 API Key。"
    provider = detect_provider(key, probe=True)
    if not provider:
        return None, [], "无法识别这是哪一家的 API Key。请确认是 Gemini、ChatGPT 或 Claude 的 Key。"
    try:
        if provider == PROVIDER_GEMINI:
            client = gapi.make_client(key)
            names: List[str] = []
            for model in client.models.list():
                name = _clean_model_name(
                    getattr(model, "name", "") or getattr(model, "display_name", "") or ""
                )
                if name:
                    names.append(name)
            image_names = [
                n
                for n in names
                if any(token in n.lower() for token in ("image", "nano-banana"))
            ]
            models = image_names or names
        elif provider == PROVIDER_OPENAI:
            models = openai_image.list_image_models(key)
        else:
            models = claude_api.list_models(key)
    except Exception as e:
        return (
            provider,
            fallback_models(provider),
            f"已识别为 {PROVIDER_LABELS[provider]}，但在线查询模型失败：{_short_error(e)}。下面先列出常用模型，你可以直接选择。",
        )
    ordered = _prefer_known(provider, _unique(models))
    if not ordered:
        return (
            provider,
            fallback_models(provider),
            f"已识别为 {PROVIDER_LABELS[provider]}，但没有返回可用模型。下面先列出常用模型，你可以直接选择。",
        )
    return provider, ordered, ""


def model_choices(
    provider: str, models: List[str], image_size: str = ""
) -> List[Tuple[str, str]]:
    choices: List[Tuple[str, str]] = []
    for name in models:
        label = f"{name}    {pricing.cost_label(provider, name, image_size)}"
        choices.append((label, name))
    return choices


def format_model_list(
    provider: str, models: List[str], image_size: str = "", error: str = ""
) -> str:
    if error and not models:
        return error
    label = PROVIDER_LABELS.get(provider, provider)
    lines = [f"已识别为 **{label}**。"]
    if provider == PROVIDER_CLAUDE:
        lines.append("")
        lines.append("Claude 可以列出模型，但目前不能直接生成图片。出图请换 Gemini 或 ChatGPT 的 Key。")
    if error:
        lines.append("")
        lines.append(error)
    lines.append("")
    lines.append("| 模型 | 预估成本 |")
    lines.append("| --- | --- |")
    for name in models[:40]:
        lines.append(f"| `{name}` | {pricing.cost_label(provider, name, image_size)} |")
    if len(models) > 40:
        lines.append("")
        lines.append(f"还有 {len(models) - 40} 个模型未全部列出。")
    lines.append("")
    lines.append("成本是公开标价估算，不含重试、参考图输入和税费。")
    return "\n".join(lines)


def make_runtime(api_key: str, provider: Optional[str] = None) -> Tuple[str, Any]:
    provider = provider or detect_provider(api_key, probe=True)
    if not provider:
        raise ValueError("无法识别 API Key 所属厂商。")
    if provider == PROVIDER_GEMINI:
        return provider, gapi.make_client(api_key)
    if provider == PROVIDER_OPENAI:
        return provider, openai_image.make_client(api_key)
    return provider, api_key.strip()


def generate_one(
    provider: str,
    runtime: Any,
    model: str,
    prompt: str,
    refs: List[Tuple[bytes, str]],
    aspect_ratio: str,
    image_size: str = "",
) -> Tuple[Optional[Image.Image], str, Optional[str]]:
    if provider == PROVIDER_GEMINI:
        return gapi.generate_one(runtime, model, prompt, refs, aspect_ratio, image_size)
    if provider == PROVIDER_OPENAI:
        return openai_image.generate_one(
            runtime, model, prompt, refs, aspect_ratio, image_size
        )
    return claude_api.generate_one(
        runtime, model, prompt, refs, aspect_ratio, image_size
    )


def save_prefix(provider: str) -> str:
    if provider == PROVIDER_OPENAI:
        return "openai_"
    if provider == PROVIDER_CLAUDE:
        return "claude_"
    return "gemini_"
