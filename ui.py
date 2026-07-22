"""Gradio UI + handler functions for gemini_image_tool."""

from __future__ import annotations

import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any, Generator, List, Optional, Tuple

import gradio as gr

import gemini_api as api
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
        return "请先输入 Gemini API Key。"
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
    """Return ``(normalized_choice, api_value)``.

    ``api_value`` is the string passed to the API (empty string == auto).
    """
    normalized = (choice or "").strip()
    if normalized not in api.ASPECT_RATIO_OPTIONS:
        normalized = api.ASPECT_RATIO_AUTO
    value = "" if normalized == api.ASPECT_RATIO_AUTO else normalized
    return normalized, value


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
    elapsed_sec: float,
    errors: List[str],
    text_output: str = "",
    extra: str = "",
) -> str:
    ratio_text = aspect_ratio if aspect_ratio else "模型默认"
    lines = [
        f"生成完成：成功 **{len(saved_paths)}/{requested_count}** 张。（模式：{mode_label}）",
        "",
        f"保存目录：`{save_dir}`",
        f"画幅比例：`{ratio_text}`（像素尺寸由模型决定）",
        f"请求耗时：`{elapsed_sec:.2f}s`",
    ]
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
    model = (model_name or "").strip() or api.DEFAULT_MODEL
    state.save_last_model(model)

    normalized_choice, aspect_ratio = _resolve_aspect_ratio(aspect_ratio_choice)
    state.save_last_aspect_ratio(
        normalized_choice, api.ASPECT_RATIO_OPTIONS, api.ASPECT_RATIO_AUTO
    )

    save_dir = _resolve_save_dir(output_dir)
    refs = api.load_reference_images(reference_images)
    client = api.make_client(api_key)
    mode_label = "实时并发" if enable_parallel else "实时串行"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    saved_paths: List[str] = []
    errors: List[str] = []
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
                image, save_dir, timestamp, len(saved_paths) + 1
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
                    api.generate_one, client, model, prompt, refs, aspect_ratio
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
            image, text, err_msg = api.generate_one(
                client, model, prompt, refs, aspect_ratio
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
            request_elapsed_sec=elapsed_sec,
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
        elapsed_sec=elapsed_sec,
        errors=errors,
        text_output=last_text_output,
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
    model = (model_name or "").strip() or api.DEFAULT_MODEL
    state.save_last_model(model)

    normalized_choice, aspect_ratio = _resolve_aspect_ratio(aspect_ratio_choice)
    state.save_last_aspect_ratio(
        normalized_choice, api.ASPECT_RATIO_OPTIONS, api.ASPECT_RATIO_AUTO
    )

    save_dir = _resolve_save_dir(output_dir)
    refs = api.load_reference_images(reference_images)
    client = api.make_client(api_key)

    progress(0.0, desc="正在创建 Batch 任务…")
    yield [], "正在创建 Batch 任务…", history_noop, batch_dd_noop

    try:
        batch_job = api.create_batch_job(
            client, model, prompt, refs, aspect_ratio, image_count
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
    generated_images, text_outputs = api.collect_batch_outputs(batch_job)
    if not generated_images:
        yield (
            [],
            f"Batch 完成但未返回图片。任务：`{job_name}`",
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
        request_elapsed_sec=elapsed_sec,
    )

    progress(1.0, desc="完成")
    message = _final_message(
        saved_paths=saved_paths,
        save_dir=save_dir,
        requested_count=image_count,
        mode_label="Batch",
        aspect_ratio=aspect_ratio,
        elapsed_sec=elapsed_sec,
        errors=[],
        text_output=text_outputs[-1] if text_outputs else "",
        extra=f"Batch 任务：`{job_name}`",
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
        return [], "请先输入 Gemini API Key。", batch_dd_noop

    normalized_name = state.normalize_batch_name(batch_name)
    if not normalized_name:
        return [], "请先输入 Batch 任务名（例如 `batches/xxx`）。", batch_dd_noop

    save_dir = _resolve_save_dir(output_dir)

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

    generated_images, text_outputs = api.collect_batch_outputs(batch_job)
    if not generated_images:
        return (
            [],
            f"Batch 已成功但没有可下载图片。任务：`{normalized_name}`",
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
        request_elapsed_sec=0.0,
    )
    state.record_batch_job(normalized_name)

    message = _final_message(
        saved_paths=saved_paths,
        save_dir=save_dir,
        requested_count=len(generated_images),
        mode_label="Batch 补拉",
        aspect_ratio="",
        elapsed_sec=0.0,
        errors=[],
        text_output=text_outputs[-1] if text_outputs else "",
        extra=f"Batch 任务：`{normalized_name}`",
    )
    return saved_paths, message, _batch_history_update()


# --------------------------------------------------------------------------- #
# Gradio Blocks
# --------------------------------------------------------------------------- #
def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Gemini 参考图生成器") as demo:
        gr.Markdown("## Gemini 参考图生成器")
        gr.Markdown(
            "拖拽多张参考图，输入 prompt，调用 Gemini API 生成图片。"
            "每张图独立重试，生成过程会流式刷新进度与已保存图片。"
        )

        with gr.Row():
            api_key_input = gr.Textbox(
                label="Gemini API Key",
                type="password",
                placeholder="粘贴你的 API Key（不会保存）",
                value=os.getenv("GEMINI_API_KEY", ""),
            )
            model_input = gr.Textbox(
                label="模型名",
                value=state.get_last_model(api.DEFAULT_MODEL),
                placeholder="例如: gemini-2.0-flash-preview-image-generation",
            )
        with gr.Row():
            list_models_btn = gr.Button("查询可用模型")
        with gr.Accordion("可用模型列表（点击展开/收起）", open=False):
            model_list_output = gr.Markdown()

        prompt_input = gr.Textbox(
            label="Prompt",
            lines=4,
            placeholder="例如：保留主体构图，做成赛博朋克风格，霓虹灯，电影感光影",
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
        with gr.Row():
            image_count_input = gr.Slider(
                label="生成张数",
                minimum=1,
                maximum=MAX_IMAGES_PER_RUN,
                step=1,
                value=DEFAULT_IMAGE_COUNT,
            )
            aspect_ratio_input = gr.Dropdown(
                label="分辨率（画幅比例）",
                choices=api.ASPECT_RATIO_OPTIONS,
                value=state.get_last_aspect_ratio(
                    api.ASPECT_RATIO_OPTIONS, api.ASPECT_RATIO_AUTO
                ),
                allow_custom_value=False,
                info="可选：1:1, 2:3, 3:2, 3:4, 4:3, 9:16, 16:9, 21:9",
            )
            output_dir_input = gr.Textbox(
                label="保存目录",
                value=DEFAULT_OUTPUT_DIR,
                placeholder="例如：./generated_images 或 /Users/you/Pictures",
            )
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
        with gr.Row():
            delete_confirm_input = gr.Checkbox(
                label="确认删除保存目录下所有本工具生成图片",
                value=False,
            )
            delete_images_btn = gr.Button("删除所有生成图片")

        with gr.Row():
            realtime_btn = gr.Button("实时生成", variant="primary")
            batch_btn = gr.Button("Batch生成")
        with gr.Row():
            batch_history_dd = gr.Dropdown(
                label="历史 Batch 任务（创建后自动保存，最近 50 条）",
                choices=state.batch_history_dropdown_choices(),
                interactive=True,
            )
            fill_batch_from_history_btn = gr.Button("将所选填入补拉框")
            refresh_batch_history_btn = gr.Button("刷新 Batch 历史")
        with gr.Row():
            batch_name_input = gr.Textbox(
                label="补拉 Batch 任务名",
                placeholder="例如：batches/oetfqb9pkryyfvwyrrsy6jm72efrg4wbrowk",
            )
            fetch_batch_btn = gr.Button("按任务ID补拉结果")

        output_gallery = gr.Gallery(label="生成结果", preview=True, height=480)
        output_text = gr.Markdown()

        realtime_btn.click(
            fn=generate_image_stream,
            inputs=[
                api_key_input,
                model_input,
                prompt_input,
                images_input,
                image_count_input,
                aspect_ratio_input,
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
        list_models_btn.click(
            fn=api.list_available_models,
            inputs=[api_key_input],
            outputs=[model_list_output],
        )
        delete_images_btn.click(
            fn=api.delete_generated_images,
            inputs=[output_dir_input, delete_confirm_input],
            outputs=[output_gallery, output_text],
        )

    return demo
