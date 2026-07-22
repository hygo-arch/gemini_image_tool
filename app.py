"""Entry point for gemini_image_tool.

Run with: ``python app.py``
"""

from __future__ import annotations


def _patch_gradio_client_bool_schema() -> None:
    """Workaround for gradio_client 1.3.0 bug:
    ``get_type({})`` is called with a bool when JSON schema's
    ``additionalProperties`` is ``True``/``False`` (pydantic 2 emits these).
    Without this patch the GET ``/info`` endpoint logs a noisy traceback.
    """
    try:
        from gradio_client import utils as gc_utils
    except Exception:
        return

    original_get_type = gc_utils.get_type

    def safe_get_type(schema):
        if not isinstance(schema, dict):
            return "any"
        return original_get_type(schema)

    original_to_python = gc_utils._json_schema_to_python_type

    def safe_to_python(schema, defs):
        if not isinstance(schema, dict):
            return "Any"
        return original_to_python(schema, defs)

    gc_utils.get_type = safe_get_type
    gc_utils._json_schema_to_python_type = safe_to_python


_patch_gradio_client_bool_schema()

from ui import build_demo  # noqa: E402  (import after patching)


if __name__ == "__main__":
    # queue() 是 generator/Progress 流式输出的前置条件（Gradio 3.x/4.x 都要求）
    build_demo().queue().launch()
