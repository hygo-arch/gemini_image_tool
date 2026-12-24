"""Gradio UI + handler functions for gemini_image_tool."""

from __future__ import annotations

import html
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Generator, List, Optional, Tuple

import gradio as gr

import gemini_api as api
import pricing
import providers
import state


# --------------------------------------------------------------------------- #
# Limits / UI constants
# --------------------------------------------------------------------------- #
MAX_IMAGES_PER_RUN = 20
MAX_PARALLEL_WORKERS = 10
DEFAULT_IMAGE_COUNT = 10
DEFAULT_PARALLEL_WORKERS = 4
DEFAULT_OUTPUT_DIR = "./generated_images"
BATCH_DEADLINE_SEC = 15 * 60
BATCH_POLL_INTERVAL_SEC = 3
STUDIO_CSS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "studio.css")
EMPTY_COST_HTML = (
    "<div class='cost-card cost-card-empty'>"
    "识别 Key 并选择模型后，这里会显示单张和本次出图的预估成本。"
    "</div>"
)


def studio_theme() -> gr.Theme:
    return gr.themes.Soft(
        primary_hue="stone",
        secondary_hue="stone",
        neutral_hue="stone",
        radius_size="lg",
        font=[
            gr.themes.GoogleFont("Manrope"),
            "PingFang SC",
            "Hiragino Sans GB",
            "sans-serif",
        ],
    ).set(
        body_background_fill="#efe8dc",
        body_background_fill_dark="#efe8dc",
        body_text_color="#221e19",
        body_text_color_dark="#221e19",
        body_text_color_subdued="#6d6458",
        body_text_color_subdued_dark="#6d6458",
        background_fill_primary="#fffdf8",
        background_fill_primary_dark="#fffdf8",
        background_fill_secondary="#f6efe4",
        background_fill_secondary_dark="#f6efe4",
        block_background_fill="#fffdf8",
        block_background_fill_dark="#fffdf8",
        block_border_color="#eadfce",
        block_border_color_dark="#eadfce",
        block_label_text_color="#5f564b",
        block_label_text_color_dark="#5f564b",
        block_title_text_color="#221e19",
        block_title_text_color_dark="#221e19",
        input_background_fill="#fffaf3",
        input_background_fill_dark="#fffaf3",
        button_primary_background_fill="#1f3d36",
        button_primary_background_fill_dark="#1f3d36",
        button_primary_background_fill_hover="#18312b",
        button_primary_background_fill_hover_dark="#18312b",
        button_primary_text_color="#f7f1e6",
        button_primary_text_color_dark="#f7f1e6",
        button_secondary_background_fill="#f4ece1",
        button_secondary_background_fill_dark="#f4ece1",
        button_secondary_text_color="#2b261f",
        button_secondary_text_color_dark="#2b261f",
        border_color_primary="#e2d6c6",
        border_color_primary_dark="#e2d6c6",
    )


# --------------------------------------------------------------------------- #
# Prompt-history helpers
# --------------------------------------------------------------------------- #
def _prompt_history_update(selected: Optional[List[str]] = None) -> Any:
    history = state.get_prompt_history()
    keep_selected = [x for x in (selected or []) if x in history]
    return gr.update(choices=history, value=keep_selected)


def _batch_history_update() -> Any:
    return gr.update(choices=state.batch_history_dropdown_choices(), value=None)


def apply_prompt_history(
    selected_prompts: Optional[List[str]],
    current_prompt: str,
    append_mode: bool,
) -> str:
    def _normalize(text: str) -> str:
        return re.sub(r"\s+", " ", (text or "").strip()).lower()

    selected = [
        x.strip()
        for x in (selected_prompts or [])
        if isinstance(x, str) and x.strip()
    ]
    if not selected:
        return current_prompt or ""
    selected_text = "\n\n".join(selected)
    if not append_mode:
        return selected_text

    current = (current_prompt or "").strip()
    if not current:
        return selected_text

    normalized_current = _normalize(current)
    to_append: List[str] = []
    seen: set = set()
    for item in selected:
        normalized_item = _normalize(item)
        if not normalized_item or normalized_item in seen:
            continue
        seen.add(normalized_item)
        if normalized_item in normalized_current:
            continue
        to_append.append(item)

    if not to_append:
        return current
    return f"{current}\n\n" + "\n\n".join(to_append)


def apply_batch_history_to_textbox(selected: Optional[str]) -> str:
    return state.parse_batch_history_choice(selected)


def refresh_prompt_history(selected: Optional[List[str]]) -> Any:
    return _prompt_history_update(selected)


def refresh_batch_history() -> Any:
    return _batch_history_update()


# --------------------------------------------------------------------------- #
# Validation helpers
# --------------------------------------------------------------------------- #
def _validate_common(
    api_key: str,
    prompt: str,
    image_count: int,
) -> Optional[str]:
    if not api_key or not api_key.strip():
        return "请先输入 API Key。"
    if not prompt or not prompt.strip():
        return "请先输入 prompt。"
    try:
        image_count = int(image_count)
    except (TypeError, ValueError):
        return "生成数量无效。"
    if image_count < 1:
        return "生成数量必须 >= 1。"
    if image_count > MAX_IMAGES_PER_RUN:
        return f"为避免请求过多，单次最多生成 {MAX_IMAGES_PER_RUN} 张。"
    return None


def _resolve_save_dir(output_dir: str) -> str:
    save_dir = (output_dir or "").strip() or DEFAULT_OUTPUT_DIR
    save_dir = os.path.abspath(os.path.expanduser(save_dir))
    os.makedirs(save_dir, exist_ok=True)
    return save_dir


def _resolve_aspect_ratio(choice: str) -> Tuple[str, str]:
    return api.resolve_aspect_ratio(choice)


def _resolve_image_size(choice: str) -> Tuple[str, str]:
    return api.resolve_image_size(choice)


def _ref_warning_text(warnings: List[str]) -> str:
    if not warnings:
        return ""
    lines = ["参考图提示："]
    lines.extend(f"- {w}" for w in warnings[:5])
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Message builders
# --------------------------------------------------------------------------- #
def _progress_message(
    completed: int,
    target: int,
    saved: int,
    errors: List[str],
    mode_label: str,
) -> str:
    lines = [
        f"**{mode_label}**  进度：{completed}/{target}  · 已保存 {saved} 张"
    ]
    if errors:
        lines.append("")
        lines.append(f"失败 {len(errors)} 次（最近 3 条）：")
        for err in errors[-3:]:
            lines.append(f"- {err}")
    return "\n".join(lines)


def _final_message(
    *,
    saved_paths: List[str],
    save_dir: str,
    requested_count: int,
    mode_label: str,
    aspect_ratio: str,
    image_size: str,
    elapsed_sec: float,
    errors: List[str],
    text_output: str = "",
    extra: str = "",
    provider: str = "",
    model: str = "",
) -> str:
    ratio_text = aspect_ratio if aspect_ratio else "模型默认"
    size_text = image_size if image_size else "模型默认"
    lines = [
        f"生成完成：成功 **{len(saved_paths)}/{requested_count}** 张。（模式：{mode_label}）",
        "",
        f"保存目录：`{save_dir}`",
        f"画幅比例：`{ratio_text}`",
        f"输出尺寸：`{size_text}`",
        f"请求耗时：`{elapsed_sec:.2f}s`",
    ]
    if provider and model:
        unit = pricing.cost_label(provider, model, image_size)
        run_cost = pricing.estimate_run_cost(
            provider, model, len(saved_paths), image_size
        )
        lines.append(f"预估成本：{unit}")
        if run_cost is not None:
            lines.append(f"本次约 `${run_cost:.4f}`（按成功张数估算）")
    if errors:
        lines.append("")
        lines.append(f"失败 {len(errors)} 次（展示最近 5 条）：")
        for err in errors[-5:]:
            lines.append(f"- {err}")
    if text_output:
        lines.append("")
        lines.append("模型文本输出：")
        lines.append(text_output.strip())
    if extra:
        lines.append("")
        lines.append(extra)
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Realtime generation (streaming generator)
# --------------------------------------------------------------------------- #
def generate_image_stream(
    api_key: str,
    model_name: str,
    prompt: str,
    reference_images: Optional[List[Any]],
    image_count: int,
    aspect_ratio_choice: str,
    image_size_choice: str,
    output_dir: str,
    enable_parallel: bool,
    parallel_workers: int,
    progress: gr.Progress = gr.Progress(track_tqdm=False),
) -> Generator[Tuple[List[str], str, Any], None, None]:
    started_at = time.perf_counter()
    history_noop = _prompt_history_update()

    err = _validate_common(api_key, prompt, image_count)
    if err:
        yield [], err, history_noop
        return

    try:
        parallel_workers = int(parallel_workers)
    except (TypeError, ValueError):
        yield [], "并发数无效。", history_noop
        return
    if parallel_workers < 1:
        yield [], "并发数必须 >= 1。", history_noop
        return
    parallel_workers = min(parallel_workers, MAX_PARALLEL_WORKERS)

    prompt = prompt.strip()
    image_count = int(image_count)
    try:
        provider, client = providers.make_runtime(api_key)
    except Exception as e:
        yield [], str(e), history_noop
        return
    if provider == providers.PROVIDER_CLAUDE:
        yield [], "Claude API 目前不能直接生成图片。请改用 Gemini 或 ChatGPT 的 API Key。", history_noop
        return

    model = (model_name or "").strip() or providers.default_model_for(provider)
    if provider == providers.PROVIDER_GEMINI:
        model = api.normalize_model_name(model)
        if model.startswith("gpt-") or model.startswith("claude-"):
            model = providers.default_model_for(provider)
    elif provider == providers.PROVIDER_OPENAI and not (
        model.startswith("gpt-image") or "image" in model
    ):
        model = providers.default_model_for(provider)
    state.save_last_model(model)
    state.save_last_image_count(image_count)

    normalized_choice, aspect_ratio = _resolve_aspect_ratio(aspect_ratio_choice)
    state.save_last_aspect_ratio(
        normalized_choice, api.ASPECT_RATIO_OPTIONS, api.ASPECT_RATIO_AUTO
    )
    normalized_size, image_size = _resolve_image_size(image_size_choice)
    state.save_last_image_size(
        normalized_size, api.IMAGE_SIZE_OPTIONS, api.IMAGE_SIZE_AUTO
    )

    save_dir = _resolve_save_dir(output_dir)
    state.save_last_output_dir(output_dir or DEFAULT_OUTPUT_DIR)
    refs, ref_warnings = api.load_reference_images(reference_images)
    if reference_images and not refs:
        yield [], "参考图都没能读取成功，请重新上传后再试。\n\n" + _ref_warning_text(ref_warnings), history_noop
        return
    prefix = providers.save_prefix(provider)
    mode_label = "实时并发" if enable_parallel else "实时串行"
    timestamp = api.make_timestamp()

    saved_paths: List[str] = []
    errors: List[str] = list(ref_warnings)
    last_text_output = ""

    def _record_result(image, text, err_msg, slot_idx) -> None:
        nonlocal last_text_output
        if err_msg:
            errors.append(f"#{slot_idx}: {err_msg}")
            return
        if text:
            last_text_output = text
        if image is not None:
            path = api.save_single_image(
                image, save_dir, timestamp, slot_idx, prefix=prefix
            )
            if path:
                saved_paths.append(path)
            else:
                errors.append(f"#{slot_idx}: 保存到磁盘失败")

    progress(0.0, desc=f"准备生成（0/{image_count}）")
    yield saved_paths, _progress_message(0, image_count, 0, errors, mode_label), history_noop

    if enable_parallel:
        worker_count = min(parallel_workers, image_count)
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            future_to_idx = {
                executor.submit(
                    providers.generate_one,
                    provider,
                    client,
                    model,
                    prompt,
                    refs,
                    aspect_ratio,
                    image_size,
                ): idx
                for idx in range(1, image_count + 1)
            }
            completed = 0
            for future in as_completed(future_to_idx):
                slot = future_to_idx[future]
                completed += 1
                try:
                    image, text, err_msg = future.result()
                except Exception as e:  # 理论上 generate_one 已经兜住了
                    image, text, err_msg = None, "", f"{type(e).__name__}: {e}"
                _record_result(image, text, err_msg, slot)
                progress(
                    completed / image_count,
                    desc=f"已完成 {completed}/{image_count}",
                )
                yield (
                    saved_paths,
                    _progress_message(
                        completed, image_count, len(saved_paths), errors, mode_label
                    ),
                    history_noop,
                )
    else:
        for slot in range(1, image_count + 1):
            image, text, err_msg = providers.generate_one(
                provider, client, model, prompt, refs, aspect_ratio, image_size
            )
            _record_result(image, text, err_msg, slot)
            progress(slot / image_count, desc=f"已完成 {slot}/{image_count}")
            yield (
                saved_paths,
                _progress_message(
                    slot, image_count, len(saved_paths), errors, mode_label
                ),
                history_noop,
            )

    elapsed_sec = time.perf_counter() - started_at

    if saved_paths:
        history = state.record_prompt_history(prompt)
        state.append_generation_records(
            timestamp=timestamp,
            model=model,
            prompt=prompt,
            output_dir=save_dir,
            saved_paths=saved_paths,
            requested_count=image_count,
            parallel_mode=enable_parallel,
            parallel_workers=parallel_workers,
            reference_count=len(refs),
            aspect_ratio=aspect_ratio or "auto",
            image_size=image_size or "auto",
            request_elapsed_sec=elapsed_sec,
            provider=provider,
        )
        history_update = gr.update(choices=history, value=[])
    else:
        history_update = history_noop

    if not saved_paths and not errors:
        # 罕见：没保存任何图也没错误（例如 image_count=0 已被前面挡住）
        errors.append("未知原因：没有生成任何图片。")

    message = _final_message(
        saved_paths=saved_paths,
        save_dir=save_dir,
        requested_count=image_count,
        mode_label=mode_label,
        aspect_ratio=aspect_ratio,
        image_size=image_size,
        elapsed_sec=elapsed_sec,
        errors=errors,
        text_output=last_text_output,
        provider=provider,
        model=model,
    )
    yield saved_paths, message, history_update


# --------------------------------------------------------------------------- #
# Batch generation (streaming generator)
# --------------------------------------------------------------------------- #
def generate_image_batch_stream(
    api_key: str,
    model_name: str,
    prompt: str,
    reference_images: Optional[List[Any]],
    image_count: int,
    aspect_ratio_choice: str,
    image_size_choice: str,
    output_dir: str,
    _enable_parallel: bool,
    _parallel_workers: int,
    progress: gr.Progress = gr.Progress(track_tqdm=False),
) -> Generator[Tuple[List[str], str, Any, Any], None, None]:
    started_at = time.perf_counter()
    history_noop = _prompt_history_update()
    batch_dd_noop = gr.update()

    err = _validate_common(api_key, prompt, image_count)
    if err:
        yield [], err, history_noop, batch_dd_noop
        return

    prompt = prompt.strip()
    image_count = int(image_count)
    provider = providers.detect_provider(api_key, probe=True)
    if provider != providers.PROVIDER_GEMINI:
        label = providers.PROVIDER_LABELS.get(provider or "", "当前 Key")
        yield (
            [],
            f"Batch 目前只支持 Gemini。已识别为 {label}，请改用实时生成。",
            history_noop,
            batch_dd_noop,
        )
        return
    model = api.normalize_model_name(model_name)
    state.save_last_model(model)
    state.save_last_image_count(image_count)

    normalized_choice, aspect_ratio = _resolve_aspect_ratio(aspect_ratio_choice)
    state.save_last_aspect_ratio(
        normalized_choice, api.ASPECT_RATIO_OPTIONS, api.ASPECT_RATIO_AUTO
    )
    normalized_size, image_size = _resolve_image_size(image_size_choice)
    state.save_last_image_size(
        normalized_size, api.IMAGE_SIZE_OPTIONS, api.IMAGE_SIZE_AUTO
    )

    save_dir = _resolve_save_dir(output_dir)
    state.save_last_output_dir(output_dir or DEFAULT_OUTPUT_DIR)
    refs, ref_warnings = api.load_reference_images(reference_images)
    if reference_images and not refs:
        yield (
            [],
            "参考图都没能读取成功，请重新上传后再试。\n\n" + _ref_warning_text(ref_warnings),
            history_noop,
            batch_dd_noop,
        )
        return
    client = api.make_client(api_key)

    progress(0.0, desc="正在创建 Batch 任务…")
    yield [], "正在创建 Batch 任务…", history_noop, batch_dd_noop

    try:
        batch_job = api.create_batch_job(
            client, model, prompt, refs, aspect_ratio, image_count, image_size
        )
    except Exception as e:
        yield [], f"Batch 创建失败：{e}", history_noop, batch_dd_noop
        return

    job_name = getattr(batch_job, "name", "")
    if job_name:
        state.record_batch_job(job_name)
    batch_dd_update = _batch_history_update()

    progress(0.05, desc=f"Batch 创建成功，轮询中（{job_name}）")
    yield (
        [],
        f"Batch 创建成功：`{job_name}`\n\n等待任务完成（最多 {BATCH_DEADLINE_SEC // 60} 分钟）。",
        history_noop,
        batch_dd_update,
    )

    polled = 0
    while True:
        state_text = api.get_batch_state(batch_job)
        if "SUCCEEDED" in state_text:
            break
        if any(x in state_text for x in ("FAILED", "CANCELLED", "EXPIRED")):
            yield (
                [],
                f"Batch 任务失败，状态：`{state_text}`，任务：`{job_name}`",
                history_noop,
                batch_dd_update,
            )
            return
        if time.perf_counter() - started_at > BATCH_DEADLINE_SEC:
            yield (
                [],
                (
                    f"Batch 超时（>{BATCH_DEADLINE_SEC}s），请稍后用任务名补拉：`{job_name}`"
                ),
                history_noop,
                batch_dd_update,
            )
            return

        time.sleep(BATCH_POLL_INTERVAL_SEC)
        polled += 1
        elapsed = int(time.perf_counter() - started_at)
        # 粗略展示进度（基于截止时间），最多到 0.95
        frac = min(0.95, 0.05 + elapsed / BATCH_DEADLINE_SEC)
        progress(frac, desc=f"轮询中（{state_text or 'PENDING'}，已等 {elapsed}s）")
        if polled % 3 == 0:  # 减少 UI 消息刷屏
            yield (
                [],
                (
                    f"Batch 任务：`{job_name}`\n\n"
                    f"当前状态：`{state_text or 'UNKNOWN'}`，已等待 {elapsed}s。"
                ),
                history_noop,
                batch_dd_update,
            )
        try:
            batch_job = client.batches.get(name=job_name)
        except Exception as e:
            yield (
                [],
                f"查询 Batch 状态失败：{e}，任务：`{job_name}`",
                history_noop,
                batch_dd_update,
            )
            return

    # 成功完成，收集结果
    progress(0.97, desc="收集结果并保存…")
    generated_images, text_outputs, batch_errors = api.collect_batch_outputs(batch_job)
    if not generated_images:
        extra = ""
        if batch_errors:
            extra = "\n\n失败条目：\n" + "\n".join(f"- {e}" for e in batch_errors[:8])
        yield (
            [],
            f"Batch 完成但未返回图片。任务：`{job_name}`{extra}",
            history_noop,
            batch_dd_update,
        )
        return

    timestamp, saved_paths = api.save_generated_images(
        generated_images=generated_images,
        save_dir=save_dir,
        image_count=image_count,
    )
    elapsed_sec = time.perf_counter() - started_at

    history = state.record_prompt_history(prompt)
    state.append_generation_records(
        timestamp=timestamp,
        model=model,
        prompt=prompt,
        output_dir=save_dir,
        saved_paths=saved_paths,
        requested_count=image_count,
        parallel_mode=False,
        parallel_workers=1,
        reference_count=len(refs),
        aspect_ratio=aspect_ratio or "auto",
        image_size=image_size or "auto",
        request_elapsed_sec=elapsed_sec,
        provider=providers.PROVIDER_GEMINI,
    )

    progress(1.0, desc="完成")
    extra_lines = [f"Batch 任务：`{job_name}`"]
    if ref_warnings:
        extra_lines.append(_ref_warning_text(ref_warnings))
    message = _final_message(
        saved_paths=saved_paths,
        save_dir=save_dir,
        requested_count=image_count,
        mode_label="Batch",
        aspect_ratio=aspect_ratio,
        image_size=image_size,
        elapsed_sec=elapsed_sec,
        errors=batch_errors,
        text_output=text_outputs[-1] if text_outputs else "",
        extra="\n".join(extra_lines),
        provider=providers.PROVIDER_GEMINI,
        model=model,
    )
    yield saved_paths, message, gr.update(choices=history, value=[]), batch_dd_update


# --------------------------------------------------------------------------- #
# Batch fetch (non-streaming; usually fast)
# --------------------------------------------------------------------------- #
def fetch_batch_result(
    api_key: str,
    batch_name: str,
    output_dir: str,
) -> Tuple[List[str], str, Any]:
    batch_dd_noop = gr.update()
    if not api_key or not api_key.strip():
        return [], "请先输入 API Key。", batch_dd_noop

    normalized_name = state.normalize_batch_name(batch_name)
    if not normalized_name:
        return [], "请先输入 Batch 任务名（例如 `batches/xxx`）。", batch_dd_noop

    save_dir = _resolve_save_dir(output_dir)
    provider = providers.detect_provider(api_key, probe=True)
    if provider != providers.PROVIDER_GEMINI:
        return [], "Batch 补拉只支持 Gemini Key。", batch_dd_noop

    try:
        client = api.make_client(api_key)
        batch_job = client.batches.get(name=normalized_name)
    except Exception as e:
        return [], f"查询 Batch 失败：{e}", batch_dd_noop

    state_text = api.get_batch_state(batch_job)
    if "SUCCEEDED" not in state_text:
        return (
            [],
            (
                "任务尚未成功完成，当前状态："
                f"`{state_text or 'UNKNOWN'}`，任务：`{normalized_name}`"
            ),
            batch_dd_noop,
        )

    generated_images, text_outputs, batch_errors = api.collect_batch_outputs(batch_job)
    if not generated_images:
        extra = ""
        if batch_errors:
            extra = "\n\n失败条目：\n" + "\n".join(f"- {e}" for e in batch_errors[:8])
        return (
            [],
            f"Batch 已成功但没有可下载图片。任务：`{normalized_name}`{extra}",
            batch_dd_noop,
        )

    timestamp, saved_paths = api.save_generated_images(
        generated_images=generated_images,
        save_dir=save_dir,
        image_count=len(generated_images),
    )

    state.append_generation_records(
        timestamp=timestamp,
        model="(batch_fetch)",
        prompt="(fetch_by_batch_name)",
        output_dir=save_dir,
        saved_paths=saved_paths,
        requested_count=len(generated_images),
        parallel_mode=False,
        parallel_workers=1,
        reference_count=0,
        aspect_ratio="unknown",
        image_size="unknown",
        request_elapsed_sec=0.0,
        provider=providers.PROVIDER_GEMINI,
    )
    state.record_batch_job(normalized_name)

    message = _final_message(
        saved_paths=saved_paths,
        save_dir=save_dir,
        requested_count=len(generated_images),
        mode_label="Batch 补拉",
        aspect_ratio="",
        image_size="",
        elapsed_sec=0.0,
        errors=batch_errors,
        text_output=text_outputs[-1] if text_outputs else "",
        extra=f"Batch 任务：`{normalized_name}`",
    )
    return saved_paths, message, _batch_history_update()


def _default_api_key() -> str:
    for name in (
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
    ):
        value = os.getenv(name, "").strip()
        if value:
            return value
    return ""


def detect_and_list_models(
    api_key: str,
    image_size_choice: str,
    image_count: int,
    current_model: str,
) -> Tuple[Any, str, str, str]:
    _, image_size = _resolve_image_size(image_size_choice)
    provider, models, error = providers.list_models(api_key)
    if not provider:
        return (
            gr.update(choices=[], value=None),
            current_model or "",
            EMPTY_COST_HTML,
            error or "请先输入 API Key。",
        )

    choices = providers.model_choices(provider, models, image_size)
    selected = current_model if current_model in models else (
        models[0] if models else providers.default_model_for(provider)
    )
    picker_value = selected if selected in models else None
    cost_text = _cost_summary(provider, selected, image_count, image_size)
    status = f"已识别为 **{providers.PROVIDER_LABELS.get(provider, provider)}**。请在下方选择模型。"
    if provider == providers.PROVIDER_CLAUDE:
        status += " Claude 目前不能直接生成图片。"
    if error:
        status += f" {error}"
    return (
        gr.update(choices=choices, value=picker_value),
        selected,
        cost_text,
        status,
    )


def _cost_summary(
    provider: str, model: str, image_count: int, image_size: str
) -> str:
    if not provider or not model:
        return EMPTY_COST_HTML
    unit = pricing.cost_label(provider, model, image_size)
    run_cost = pricing.estimate_run_cost(provider, model, image_count, image_size)
    run_html = ""
    if run_cost is not None:
        run_html = (
            "<div class='cost-metric'>"
            f"<span>本次 {int(image_count)} 张</span>"
            f"<strong>约 ${run_cost:.4f}</strong>"
            "</div>"
        )
    return (
        "<div class='cost-card'>"
        "<div class='cost-metric'>"
        "<span>当前模型</span>"
        f"<strong>{html.escape(model)}</strong>"
        "</div>"
        "<div class='cost-metric'>"
        "<span>单张预估</span>"
        f"<strong>{html.escape(unit)}</strong>"
        "</div>"
        f"{run_html}"
        "<p class='cost-note'>公开标价估算，实际账单可能不同。</p>"
        "</div>"
    )


def refresh_cost_summary(
    api_key: str,
    model_name: str,
    image_count: int,
    image_size_choice: str,
) -> str:
    provider = providers.detect_provider(api_key, probe=False) or ""
    _, image_size = _resolve_image_size(image_size_choice)
    model = (model_name or "").strip()
    if provider == providers.PROVIDER_GEMINI:
        model = api.normalize_model_name(model)
    return _cost_summary(provider, model, image_count, image_size)


# --------------------------------------------------------------------------- #
# Gradio Blocks
# --------------------------------------------------------------------------- #
def build_demo() -> gr.Blocks:
    with gr.Blocks(title="多模型参考图生成器", fill_width=True) as demo:
        gr.HTML(
            """
            <header class="studio-hero">
              <p class="studio-kicker">Multi-model image studio</p>
              <h1>多模型参考图生成器</h1>
              <p class="studio-lead">
                贴上 Gemini、ChatGPT 或 Claude 的 API Key。工具会自动识别厂商、列出模型，
                并在旁边标出每次出图的预估成本。
              </p>
            </header>
            """
        )

        with gr.Column(elem_classes=["studio-panel"]):
            gr.HTML("<div class='section-label'>01  接入模型</div>")
            with gr.Row():
                api_key_input = gr.Textbox(
                    label="API Key（Gemini / ChatGPT / Claude）",
                    type="password",
                    placeholder="粘贴任意一家的 API Key，失焦后会自动识别",
                    value=_default_api_key(),
                    scale=4,
                )
                list_models_btn = gr.Button(
                    "识别 Key 并列出模型",
                    elem_classes=["detect-btn"],
                    scale=1,
                    min_width=180,
                )
            provider_status = gr.Markdown(
                "尚未识别 API Key。贴上 Key 后会自动识别厂商，并列出可选模型。",
                elem_classes=["provider-status"],
            )
            recommended_model_input = gr.Radio(
                label="可用模型（含预估成本）",
                choices=[],
                value=None,
                info="识别成功后，点选其中一个模型即可。",
                elem_classes=["model-picker"],
            )
            with gr.Row():
                model_input = gr.Textbox(
                    label="模型名",
                    value=state.get_last_model(api.DEFAULT_MODEL),
                    placeholder="识别成功后会自动填入，也可以手改",
                    lines=1,
                    max_lines=1,
                    scale=2,
                )
            cost_output = gr.HTML(EMPTY_COST_HTML)

            gr.HTML("<div class='section-label'>02  提示词与参考图</div>")
            prompt_input = gr.Textbox(
                label="Prompt",
                lines=5,
                placeholder="例如：保留主体构图，做成赛博朋克风格，霓虹灯，电影感光影",
                elem_classes=["prompt-box"],
            )
            with gr.Accordion("Prompt 历史（最近 10 条）", open=False):
                prompt_history_input = gr.CheckboxGroup(
                    label="勾选历史 prompt（可多选）",
                    choices=state.get_prompt_history(),
                    value=[],
                )
                append_prompt_mode_input = gr.Checkbox(
                    label="追加模式（在当前 Prompt 后追加勾选项）",
                    value=False,
                )
                with gr.Row():
                    apply_prompt_history_btn = gr.Button("将勾选项填入 Prompt")
                    refresh_prompt_history_btn = gr.Button("刷新历史")
            images_input = gr.Files(
                label="参考图（支持拖拽，多选）",
                file_count="multiple",
                file_types=["image"],
                type="filepath",
            )

            gr.HTML("<div class='section-label'>03  出图设置</div>")
            with gr.Row():
                image_count_input = gr.Slider(
                    label="生成张数",
                    minimum=1,
                    maximum=MAX_IMAGES_PER_RUN,
                    step=1,
                    value=state.get_last_image_count(
                        DEFAULT_IMAGE_COUNT, 1, MAX_IMAGES_PER_RUN
                    ),
                )
                aspect_ratio_input = gr.Dropdown(
                    label="画幅比例",
                    choices=api.ASPECT_RATIO_OPTIONS,
                    value=state.get_last_aspect_ratio(
                        api.ASPECT_RATIO_OPTIONS, api.ASPECT_RATIO_AUTO
                    ),
                    allow_custom_value=False,
                    info="含 1:1 / 4:5 / 9:16 / 16:9 等常用比例",
                )
                image_size_input = gr.Dropdown(
                    label="输出尺寸",
                    choices=api.IMAGE_SIZE_OPTIONS,
                    value=state.get_last_image_size(
                        api.IMAGE_SIZE_OPTIONS, api.IMAGE_SIZE_AUTO
                    ),
                    allow_custom_value=False,
                    info="1K 更快，2K/4K 更清晰，也更耗时",
                )
            output_dir_input = gr.Textbox(
                label="保存目录",
                value=state.get_last_output_dir(DEFAULT_OUTPUT_DIR),
                placeholder="例如：./generated_images 或 /Users/you/Pictures",
                lines=1,
                max_lines=1,
            )
            with gr.Accordion("并发、Batch 与清理", open=False):
                with gr.Row():
                    enable_parallel_input = gr.Checkbox(
                        label="并发生成模式",
                        value=True,
                    )
                    parallel_workers_input = gr.Slider(
                        label="并发数",
                        minimum=1,
                        maximum=MAX_PARALLEL_WORKERS,
                        step=1,
                        value=DEFAULT_PARALLEL_WORKERS,
                    )
                batch_history_dd = gr.Dropdown(
                    label="历史 Batch 任务（创建后自动保存，最近 50 条）",
                    choices=state.batch_history_dropdown_choices(),
                    interactive=True,
                )
                with gr.Row():
                    fill_batch_from_history_btn = gr.Button("将所选填入补拉框")
                    refresh_batch_history_btn = gr.Button("刷新 Batch 历史")
                with gr.Row():
                    batch_name_input = gr.Textbox(
                        label="补拉 Batch 任务名",
                        placeholder="例如：batches/oetfqb9pkryyfvwyrrsy6jm72efrg4wbrowk",
                    )
                    fetch_batch_btn = gr.Button("按任务ID补拉结果")
                with gr.Row():
                    delete_confirm_input = gr.Checkbox(
                        label="确认删除保存目录下所有本工具生成图片",
                        value=False,
                    )
                    delete_images_btn = gr.Button(
                        "删除所有生成图片",
                        elem_classes=["danger-btn"],
                    )

            with gr.Row(elem_classes=["generate-bar"]):
                realtime_btn = gr.Button(
                    "实时生成",
                    variant="primary",
                    size="lg",
                    elem_classes=["generate-btn"],
                )
                batch_btn = gr.Button(
                    "Batch 生成",
                    elem_classes=["batch-btn"],
                )

        with gr.Column(elem_classes=["studio-results"]):
            gr.HTML("<div class='section-label'>生成结果</div>")
            output_gallery = gr.Gallery(
                label="生成结果",
                preview=True,
                height=420,
                columns=4,
                object_fit="contain",
                elem_classes=["result-gallery"],
                show_label=False,
            )
            output_text = gr.Markdown(
                "生成后的图片会出现在这里。",
                elem_classes=["result-status"],
            )


        realtime_btn.click(
            fn=generate_image_stream,
            inputs=[
                api_key_input,
                model_input,
                prompt_input,
                images_input,
                image_count_input,
                aspect_ratio_input,
                image_size_input,
                output_dir_input,
                enable_parallel_input,
                parallel_workers_input,
            ],
            outputs=[output_gallery, output_text, prompt_history_input],
        )
        batch_btn.click(
            fn=generate_image_batch_stream,
            inputs=[
                api_key_input,
                model_input,
                prompt_input,
                images_input,
                image_count_input,
                aspect_ratio_input,
                image_size_input,
                output_dir_input,
                enable_parallel_input,
                parallel_workers_input,
            ],
            outputs=[
                output_gallery,
                output_text,
                prompt_history_input,
                batch_history_dd,
            ],
        )
        apply_prompt_history_btn.click(
            fn=apply_prompt_history,
            inputs=[prompt_history_input, prompt_input, append_prompt_mode_input],
            outputs=[prompt_input],
        )
        refresh_prompt_history_btn.click(
            fn=refresh_prompt_history,
            inputs=[prompt_history_input],
            outputs=[prompt_history_input],
        )
        fill_batch_from_history_btn.click(
            fn=apply_batch_history_to_textbox,
            inputs=[batch_history_dd],
            outputs=[batch_name_input],
        )
        refresh_batch_history_btn.click(
            fn=refresh_batch_history,
            inputs=[],
            outputs=[batch_history_dd],
        )
        fetch_batch_btn.click(
            fn=fetch_batch_result,
            inputs=[api_key_input, batch_name_input, output_dir_input],
            outputs=[output_gallery, output_text, batch_history_dd],
        )
        detect_outputs = [
            recommended_model_input,
            model_input,
            cost_output,
            provider_status,
        ]
        list_models_btn.click(
            fn=detect_and_list_models,
            inputs=[
                api_key_input,
                image_size_input,
                image_count_input,
                model_input,
            ],
            outputs=detect_outputs,
        )
        api_key_input.blur(
            fn=detect_and_list_models,
            inputs=[
                api_key_input,
                image_size_input,
                image_count_input,
                model_input,
            ],
            outputs=detect_outputs,
        )
        recommended_model_input.change(
            fn=lambda name, current: (name or "").strip() or current,
            inputs=[recommended_model_input, model_input],
            outputs=[model_input],
        )
        for trigger in (
            model_input.change,
            image_count_input.change,
            image_size_input.change,
        ):
            trigger(
                fn=refresh_cost_summary,
                inputs=[
                    api_key_input,
                    model_input,
                    image_count_input,
                    image_size_input,
                ],
                outputs=[cost_output],
            )
        delete_images_btn.click(
            fn=api.delete_generated_images,
            inputs=[output_dir_input, delete_confirm_input],
            outputs=[output_gallery, output_text],
        )

    return demo
