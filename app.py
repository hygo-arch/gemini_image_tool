"""Entry point for gemini_image_tool.

Run with: ``python app.py``
"""

from __future__ import annotations

import os


def _load_local_env() -> None:
    """Load KEY=VALUE pairs from a local .env file if present.

    Existing environment variables win, so an exported GEMINI_API_KEY is kept.
    """
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.isfile(env_path):
        return
    try:
        with open(env_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except Exception:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = value


_load_local_env()

from ui import STUDIO_CSS_PATH, build_demo, studio_theme  # noqa: E402


if __name__ == "__main__":
    # queue() 是 generator/Progress 流式输出的前置条件
    build_demo().queue().launch(
        theme=studio_theme(),
        css_paths=STUDIO_CSS_PATH,
        footer_links=["settings"],
    )
